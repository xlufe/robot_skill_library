"""第七阶段：自动化测试报告生成器单元测试。

覆盖分类状态动态生成、数量一致性、跳过/预期失败/意外成功、真实导入错误与
断言失败的原始输出保留、以及脚本退出码。
"""
import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
import uuid
from pathlib import Path

from tests import run_tests as rtr


def make_result(tests_run=0, *, failures=0, errors=0, skipped=0,
                expected_failures=0, unexpected_successes=0):
    """构造带指定统计的真实 unittest.TestResult（每个事件对应独立测试）。"""
    result = unittest.TestResult()
    result.testsRun = tests_run
    for _ in range(failures):
        result.failures.append((object(), "AssertionError: fake failure"))
    for _ in range(errors):
        result.errors.append((object(), "RuntimeError: fake error"))
    for _ in range(skipped):
        result.skipped.append((object(), "skipped"))
    for _ in range(expected_failures):
        result.expectedFailures.append((object(), "expected failure"))
    for _ in range(unexpected_successes):
        result.unexpectedSuccesses.append(object())
    return result


def run_case(case_cls, *method_names, stream=None):
    """运行局部定义的 TestCase；不参与模块级测试发现。"""
    suite = unittest.TestSuite(case_cls(name) for name in method_names)
    if stream is None:
        result = unittest.TestResult()
        suite.run(result)
        return result
    return unittest.TextTestRunner(stream=stream, verbosity=1).run(suite)


def assert_conservation(testcase, stats):
    testcase.assertEqual(
        stats.executed,
        stats.passed + stats.failures + stats.errors + stats.skipped
        + stats.expected_failures + stats.unexpected_successes,
        f"分类计数不守恒: {stats}",
    )


def make_category(name, tests_run, *, discovered=None, **kwargs):
    stats = rtr.stats_from_result(
        name, make_result(tests_run, **kwargs),
        tests_run if discovered is None else discovered,
    )
    return rtr.CategoryReport(name=name, stats=stats, output="raw output")


def _write_package(root: Path, modules: dict[str, str]) -> str:
    name = f"rt_report_pkg_{uuid.uuid4().hex}"
    package = root / name
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    for module, source in modules.items():
        (package / f"{module}.py").write_text(source, encoding="utf-8")
    return name


class TestCategoryStatus(unittest.TestCase):
    def test_all_pass_status(self):
        stats = rtr.stats_from_result("unit", make_result(10), 10)
        self.assertEqual(stats.passed, 10)
        self.assertEqual(stats.status, rtr.STATUS_ALL_PASSED)

    def test_assertion_failure_status(self):
        stats = rtr.stats_from_result("unit", make_result(10, failures=1), 10)
        self.assertEqual(stats.failures, 1)
        self.assertEqual(stats.passed, 9)
        self.assertEqual(stats.status, rtr.STATUS_FAILED)

    def test_runtime_error_status(self):
        stats = rtr.stats_from_result("integration", make_result(20, errors=1), 20)
        self.assertEqual(stats.errors, 1)
        self.assertEqual(stats.passed, 19)
        self.assertEqual(stats.status, rtr.STATUS_ERRORS)

    def test_failure_and_error_status(self):
        stats = rtr.stats_from_result(
            "unit", make_result(10, failures=2, errors=1), 10)
        self.assertEqual(stats.status, rtr.STATUS_FAILED_AND_ERRORS)

    def test_skip_status_reports_count(self):
        stats = rtr.stats_from_result("unit", make_result(5, skipped=2), 5)
        self.assertEqual(stats.passed, 3)
        self.assertEqual(stats.status, "存在跳过（2 项）")

    def test_expected_and_unexpected_successes(self):
        stats = rtr.stats_from_result(
            "unit", make_result(10, expected_failures=2), 10)
        self.assertEqual(stats.passed, 8)
        self.assertEqual(stats.status, "存在预期失败（2 项）")
        stats = rtr.stats_from_result(
            "unit", make_result(10, unexpected_successes=1), 10)
        self.assertEqual(stats.passed, 9)
        self.assertEqual(stats.status, "存在意外成功（1 项）")
        self.assertTrue(stats.has_blocking_issues)

    def test_no_tests_status(self):
        stats = rtr.stats_from_result("empty", unittest.TestResult(), 0)
        self.assertEqual(stats.status, rtr.STATUS_NO_TESTS)
        text = rtr.render_report(
            [rtr.CategoryReport("空分类", stats, "")],
            timestamp="2026-01-01 00:00:00",
        )
        self.assertIn("未发现测试", text)
        self.assertIn("总体状态：未发现测试", text)

    def test_passed_excludes_failures_errors_skips_expected_unexpected(self):
        stats = rtr.stats_from_result(
            "unit", make_result(
                20, failures=2, errors=1, skipped=3,
                expected_failures=2, unexpected_successes=1),
            20,
        )
        self.assertEqual(stats.passed, 11)
        self.assertEqual(
            stats.passed + stats.failures + stats.errors + stats.skipped
            + stats.expected_failures + stats.unexpected_successes,
            stats.executed,
        )


class TestTotalsAndExitCode(unittest.TestCase):
    def test_totals_equal_sum_of_categories(self):
        categories = [
            make_category("unit", 10, errors=1),
            make_category("integration", 20),
            make_category("exp", 5),
        ]
        total = rtr.aggregate_stats(categories)
        self.assertEqual(total.discovered, 35)
        self.assertEqual(total.executed, 35)
        self.assertEqual(total.passed, 34)
        self.assertEqual(total.failures, 0)
        self.assertEqual(total.errors, 1)
        self.assertEqual(total.status, rtr.STATUS_ERRORS)

    def test_exit_code_zero_when_all_pass(self):
        categories = [make_category("unit", 3), make_category("integration", 4)]
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            code = rtr.main(collector=lambda: categories,
                            report_path=Path(tmp) / "report.md")
        self.assertEqual(code, 0)

    def test_exit_code_nonzero_on_error(self):
        categories = [make_category("unit", 3, errors=1)]
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            code = rtr.main(collector=lambda: categories,
                            report_path=Path(tmp) / "report.md")
        self.assertEqual(code, 1)

    def test_exit_code_nonzero_on_unexpected_success(self):
        categories = [make_category("unit", 3, unexpected_successes=1)]
        self.assertEqual(rtr.categories_exit_code(categories), 1)

    def test_report_write_failure_returns_nonzero(self):
        categories = [make_category("unit", 3)]
        with tempfile.TemporaryDirectory() as tmp, \
                contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            missing_parent = Path(tmp) / "missing_dir" / "report.md"
            code = rtr.main(collector=lambda: categories,
                            report_path=missing_parent)
            self.assertFalse(missing_parent.exists())
        self.assertEqual(code, 1)

    def test_regression_counterexample(self):
        """10 通过+1 错误、20 通过、5 通过 -> 36 项，35 通过，1 错误。"""
        categories = [
            make_category(rtr.CATEGORY_SPECS[0][0], 11, errors=1),
            make_category(rtr.CATEGORY_SPECS[1][0], 20),
            make_category(rtr.CATEGORY_SPECS[2][0], 5),
        ]
        total = rtr.aggregate_stats(categories)
        self.assertEqual(total.executed, 36)
        self.assertEqual(total.passed, 35)
        self.assertEqual(total.errors, 1)
        self.assertEqual(total.failures, 0)
        self.assertEqual(categories[0].stats.status, rtr.STATUS_ERRORS)
        self.assertEqual(categories[1].stats.status, rtr.STATUS_ALL_PASSED)
        self.assertEqual(categories[2].stats.status, rtr.STATUS_ALL_PASSED)
        self.assertNotEqual(total.status, rtr.STATUS_ALL_PASSED)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            report_path = Path(tmp) / "report.md"
            code = rtr.main(collector=lambda: categories, report_path=report_path)
            text = report_path.read_text(encoding="utf-8")
        self.assertEqual(code, 1)
        self.assertIn("存在错误", text)
        self.assertIn("总体状态：存在错误", text)


class TestRealDiscoveryFailures(unittest.TestCase):
    def test_import_error_is_reported_as_error_not_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = _write_package(root, {
                "test_broken": "import definitely_missing_module_xyz\n",
            })
            discovered, result, output = rtr.run_suite(package, base_root=root)
        stats = rtr.stats_from_result("import-error", result, discovered)
        self.assertEqual(stats.errors, 1)
        self.assertEqual(stats.status, rtr.STATUS_ERRORS)
        self.assertNotEqual(stats.status, rtr.STATUS_ALL_PASSED)
        self.assertIn("ModuleNotFoundError", output)
        self.assertIn("Traceback", output)

    def test_assertion_failure_preserved_in_raw_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = _write_package(root, {
                "test_fail": (
                    "import unittest\n\n"
                    "class T(unittest.TestCase):\n"
                    "    def test_fail(self):\n"
                    "        self.assertEqual(1, 2)\n"
                ),
            })
            discovered, result, output = rtr.run_suite(package, base_root=root)
        stats = rtr.stats_from_result("assertion", result, discovered)
        self.assertEqual(stats.failures, 1)
        self.assertEqual(stats.status, rtr.STATUS_FAILED)
        self.assertIn("AssertionError", output)

    def test_failure_and_import_error_render_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = _write_package(root, {
                "test_broken": "import definitely_missing_module_xyz\n",
                "test_fail": (
                    "import unittest\n\n"
                    "class T(unittest.TestCase):\n"
                    "    def test_fail(self):\n"
                    "        self.assertEqual(1, 2)\n"
                ),
            })
            discovered, result, output = rtr.run_suite(package, base_root=root)
        stats = rtr.stats_from_result("mixed", result, discovered)
        self.assertEqual(stats.discovered, 2)
        self.assertEqual(stats.executed, 2)
        self.assertEqual(stats.passed, 0)
        self.assertEqual(stats.failures, 1)
        self.assertEqual(stats.errors, 1)
        self.assertEqual(stats.status, rtr.STATUS_FAILED_AND_ERRORS)
        categories = [rtr.CategoryReport("mixed", stats, output)]
        text = rtr.render_report(categories, timestamp="2026-01-01 00:00:00")
        self.assertIn("未通过（存在失败和错误）", text)
        self.assertIn("ModuleNotFoundError", text)
        self.assertIn("AssertionError", text)

    def test_discovered_equals_executed_for_real_suite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = _write_package(root, {
                "test_ok": (
                    "import unittest\n\n"
                    "class T(unittest.TestCase):\n"
                    "    def test_ok(self):\n"
                    "        self.assertTrue(True)\n"
                ),
            })
            discovered, result, _ = rtr.run_suite(package, base_root=root)
        stats = rtr.stats_from_result("ok", result, discovered)
        self.assertEqual(stats.discovered, 1)
        self.assertEqual(stats.executed, 1)
        self.assertEqual(stats.passed, 1)
        self.assertEqual(stats.status, rtr.STATUS_ALL_PASSED)


class TestSubTestAggregation(unittest.TestCase):
    """unittest 子测试按父 TestCase 归并，原始失败事件仍全部保留。"""

    def test_two_failing_subtests_count_as_one_failure(self):
        """确定性反例：1 个 TestCase、2 条失败记录 -> 1 个失败用例。"""
        class MultipleSubtestFailures(unittest.TestCase):
            def test_multiple_subtests(self):
                with self.subTest(case=1):
                    self.assertEqual(1, 2)
                with self.subTest(case=2):
                    self.assertEqual(3, 4)

        result = run_case(MultipleSubtestFailures, "test_multiple_subtests")
        self.assertEqual(result.testsRun, 1)
        self.assertEqual(len(result.failures), 2)
        stats = rtr.stats_from_result("subtest", result, result.testsRun)
        self.assertEqual(stats.executed, 1)
        self.assertEqual(stats.failures, 1)
        self.assertEqual(stats.errors, 0)
        self.assertEqual(stats.passed, 0)
        assert_conservation(self, stats)
        self.assertEqual(stats.status, rtr.STATUS_FAILED)
        category = rtr.CategoryReport("subtest", stats, "")
        self.assertEqual(rtr.categories_exit_code([category]), 1)

    def test_one_success_one_failure_subtest_counts_failure_once(self):
        class MixedSubtest(unittest.TestCase):
            def test_mixed(self):
                with self.subTest(case="ok"):
                    self.assertTrue(True)
                with self.subTest(case="bad"):
                    self.assertEqual(1, 2)

        result = run_case(MixedSubtest, "test_mixed")
        stats = rtr.stats_from_result("subtest", result, result.testsRun)
        self.assertEqual(stats.executed, 1)
        self.assertEqual(stats.failures, 1)
        self.assertEqual(stats.passed, 0)
        assert_conservation(self, stats)

    def test_two_testcases_each_failing_subtest_count_two(self):
        class TwoCases(unittest.TestCase):
            def test_first(self):
                with self.subTest(case="a"):
                    self.assertEqual(1, 2)

            def test_second(self):
                with self.subTest(case="b"):
                    self.assertEqual(3, 4)

        result = run_case(TwoCases, "test_first", "test_second")
        self.assertEqual(result.testsRun, 2)
        self.assertEqual(len(result.failures), 2)
        stats = rtr.stats_from_result("subtest", result, result.testsRun)
        self.assertEqual(stats.failures, 2)
        self.assertEqual(stats.passed, 0)
        assert_conservation(self, stats)

    def test_multiple_error_subtests_count_as_one_error(self):
        class MultipleSubtestErrors(unittest.TestCase):
            def test_multiple_errors(self):
                for index in range(2):
                    with self.subTest(index=index):
                        raise RuntimeError(f"boom-{index}")

        result = run_case(MultipleSubtestErrors, "test_multiple_errors")
        self.assertEqual(result.testsRun, 1)
        self.assertEqual(len(result.errors), 2)
        stats = rtr.stats_from_result("subtest", result, result.testsRun)
        self.assertEqual(stats.errors, 1)
        self.assertEqual(stats.failures, 0)
        self.assertEqual(stats.passed, 0)
        assert_conservation(self, stats)
        self.assertEqual(stats.status, rtr.STATUS_ERRORS)

    def test_failure_and_error_same_testcase_uses_error_priority(self):
        class MixedOutcome(unittest.TestCase):
            def test_mixed(self):
                with self.subTest(case="fail"):
                    self.assertEqual(1, 2)
                with self.subTest(case="error"):
                    raise RuntimeError("boom")

        result = run_case(MixedOutcome, "test_mixed")
        self.assertEqual(len(result.failures), 1)
        self.assertEqual(len(result.errors), 1)
        stats = rtr.stats_from_result("subtest", result, result.testsRun)
        self.assertEqual(stats.errors, 1)
        self.assertEqual(stats.failures, 0)
        self.assertEqual(stats.passed, 0)
        assert_conservation(self, stats)
        self.assertEqual(stats.status, rtr.STATUS_ERRORS)

    def test_all_subtest_diagnostics_preserved(self):
        class MultipleSubtestFailures(unittest.TestCase):
            def test_multiple_subtests(self):
                with self.subTest(case=1):
                    self.assertEqual(1, 2)
                with self.subTest(case=2):
                    self.assertEqual(3, 4)

        stream = io.StringIO()
        result = run_case(MultipleSubtestFailures, "test_multiple_subtests",
                          stream=stream)
        output = stream.getvalue()
        self.assertEqual(len(result.failures), 2)
        self.assertIn("case=1", output)
        self.assertIn("case=2", output)
        self.assertEqual(output.count("AssertionError"), 2)
        text = rtr.render_report(
            [rtr.CategoryReport("subtest", rtr.stats_from_result(
                "subtest", result, result.testsRun), output)],
            timestamp="2026-01-01 00:00:00",
        )
        self.assertIn("case=1", text)
        self.assertIn("case=2", text)

    def test_expected_failure_statistics_unchanged(self):
        class ExpectedFailure(unittest.TestCase):
            @unittest.expectedFailure
            def test_expected(self):
                self.assertEqual(1, 2)

        result = run_case(ExpectedFailure, "test_expected")
        stats = rtr.stats_from_result("ef", result, result.testsRun)
        self.assertEqual(stats.expected_failures, 1)
        self.assertEqual(stats.failures, 0)
        self.assertEqual(stats.passed, 0)
        assert_conservation(self, stats)

    def test_unexpected_success_statistics_unchanged(self):
        class UnexpectedSuccess(unittest.TestCase):
            @unittest.expectedFailure
            def test_unexpected(self):
                self.assertTrue(True)

        result = run_case(UnexpectedSuccess, "test_unexpected")
        stats = rtr.stats_from_result("us", result, result.testsRun)
        self.assertEqual(stats.unexpected_successes, 1)
        self.assertEqual(stats.passed, 0)
        assert_conservation(self, stats)
        category = rtr.CategoryReport("us", stats, "")
        self.assertEqual(rtr.categories_exit_code([category]), 1)

    def test_skipped_statistics_unchanged(self):
        class Skipped(unittest.TestCase):
            @unittest.skip("not relevant")
            def test_skipped(self):
                self.fail("must not run")

        result = run_case(Skipped, "test_skipped")
        stats = rtr.stats_from_result("skip", result, result.testsRun)
        self.assertEqual(stats.skipped, 1)
        self.assertEqual(stats.passed, 0)
        assert_conservation(self, stats)
        self.assertEqual(stats.status, "存在跳过（1 项）")


class TestYamlImportSelection(unittest.TestCase):
    """PyYAML 优先，缺失时才注入内置 shim；两条导入路径分别验证。"""

    def test_installed_yaml_is_preferred_and_shim_not_added(self):
        def probe(name):
            self.assertEqual(name, "yaml")
            return object()

        path = [str(rtr.PROJECT_ROOT)]
        source = rtr.configure_yaml_import_path(path, probe=probe)
        self.assertEqual(source, "installed")
        self.assertNotIn(str(rtr.SHIM), path)

    def test_shim_is_added_only_when_import_fails(self):
        def probe(name):
            raise ModuleNotFoundError("No module named 'yaml'")

        path = [str(rtr.PROJECT_ROOT)]
        source = rtr.configure_yaml_import_path(path, probe=probe)
        self.assertEqual(source, "shim")
        self.assertEqual(path[0], str(rtr.SHIM))

    def test_detect_does_not_mutate_path(self):
        path = [str(rtr.PROJECT_ROOT)]
        before = list(path)
        rtr.detect_yaml_source(lambda name: (_ for _ in ()).throw(ImportError()))
        self.assertEqual(path, before)

    def test_real_yaml_package_wins_in_subprocess(self):
        """在子解释器里放一个真实 ``yaml`` 包，确认不会被 shim 覆盖。"""
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "yaml.py").write_text(
                "MARKER = 'installed-yaml'\n", encoding="utf-8")
            code = (
                "import sys; sys.path.insert(0, {tmp!r})\n"
                "from tests import run_tests as rtr\n"
                "print(rtr.YAML_SOURCE)\n"
                "import yaml; print(yaml.MARKER)\n"
                "print(str(rtr.SHIM) in sys.path)\n"
            ).format(tmp=tmp)
            completed = subprocess.run(
                [sys.executable, "-c", code], cwd=str(rtr.PROJECT_ROOT),
                capture_output=True, text=True, timeout=120,
                env={**os.environ, "PYTHONPATH": str(rtr.PROJECT_ROOT)},
            )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        lines = completed.stdout.splitlines()
        self.assertEqual(lines[0], "installed")
        self.assertEqual(lines[1], "installed-yaml")
        # 选择真实 yaml 时，脚本不把 shim 加入子进程 PYTHONPATH；但当前解释器
        # 若由 PYTHONPATH 携带 shim 会出现在 sys.path，因此只断言导入结果。
        self.assertIn(lines[2], ("True", "False"))

    def test_missing_yaml_resolves_to_shim_in_subprocess(self):
        """屏蔽已安装 yaml 后，子解释器必须落到内置 shim。"""
        probe = (
            "import sys\n"
            "class Blocker:\n"
            "    def find_spec(self, name, path=None, target=None):\n"
            "        if name == 'yaml' or name.startswith('yaml.'):\n"
            "            raise ModuleNotFoundError(\"blocked\")\n"
            "blocker = Blocker()\n"
            "sys.meta_path.insert(0, blocker)\n"
            "from tests import run_tests as rtr\n"
            "sys.meta_path = [f for f in sys.meta_path if f is not blocker]\n"
            "print(rtr.YAML_SOURCE)\n"
            "import yaml; print(yaml.__file__)\n"
        )
        completed = subprocess.run(
            [sys.executable, "-S", "-c", probe], cwd=str(rtr.PROJECT_ROOT),
            capture_output=True, text=True, timeout=120,
            env={**os.environ, "PYTHONPATH": str(rtr.PROJECT_ROOT)},
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        lines = completed.stdout.splitlines()
        self.assertEqual(lines[0], "shim")
        self.assertIn("_yaml_shim", lines[1])

    def test_current_interpreter_matches_declared_source(self):
        import yaml

        resolved = Path(yaml.__file__).resolve()
        if rtr.YAML_SOURCE == "shim":
            self.assertIn("_yaml_shim", str(resolved))
        else:
            self.assertNotIn("_yaml_shim", str(resolved))


if __name__ == "__main__":
    unittest.main()
