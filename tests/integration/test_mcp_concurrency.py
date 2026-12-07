"""MCP Service Context 并发执行回归测试。

覆盖：
1. 每个 run_id 独立执行记录
2. 不同 run 的 Trace 不互相污染
3. 同一个 Context 的动作串行执行
4. 不同 Context 独立并行
5. 复合技能父子调用关系正确
6. close_context 不遗留正在执行的任务
7. 共享字典与 Trace 读写线程安全
8. 一个 Context 的锁不阻塞其他 Context
"""
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor, as_completed

from core import RobotModel
from examples._setup import ALL_CLASSES
from robot_skill_mcp.service import Backend, SkillService
from runtime import MockRobotAdapter, SkillRegistry


class ServiceTestBase(unittest.TestCase):
    def setUp(self):
        self.registry = SkillRegistry()
        for cls in ALL_CLASSES:
            self.registry.register(cls())
        self.service = SkillService(registry=self.registry)

    def new_context(self):
        return self.service.create_context()["context_id"]

    def run_skill(self, cid, skill="common.math.normalize_vector", inputs=None):
        return self.service.execute_skill(
            skill, inputs or {"vector": [3, 4]}, cid,
        )


class TestTraceIsolation(ServiceTestBase):
    def test_01_each_run_has_independent_record(self):
        cid = self.new_context()
        r1 = self.run_skill(cid)
        r2 = self.run_skill(cid, inputs={"vector": [5, 12]})
        self.assertNotEqual(r1["run_id"], r2["run_id"])
        t1 = self.service.get_execution_trace(r1["run_id"])
        t2 = self.service.get_execution_trace(r2["run_id"])
        self.assertEqual(len(t1["steps"]), 1)
        self.assertEqual(len(t2["steps"]), 1)
        self.assertNotEqual(
            t1["steps"][0]["inputs"], t2["steps"][0]["inputs"],
            "不同 run 的 Trace 输入不得互相污染",
        )

    def test_02_trace_snapshot_not_mutated_by_later_runs(self):
        cid = self.new_context()
        r1 = self.run_skill(cid)
        snapshot_before = self.service.get_execution_trace(r1["run_id"])
        for _ in range(3):
            self.run_skill(cid)
        snapshot_after = self.service.get_execution_trace(r1["run_id"])
        self.assertEqual(snapshot_before, snapshot_after)

    def test_03_parent_child_relation_preserved(self):
        """复合技能的父子调用链必须正确（mock mode 注入 adapter）。"""
        from core import RobotModel
        from skills.perception.skills import build_mock_world_state

        def factory():
            return Backend(model=RobotModel.create_planar_arm(),
                           adapter=MockRobotAdapter(),
                           world=build_mock_world_state())
        service = SkillService(registry=self.registry,
                               execution_mode="mock", backend_factory=factory)
        cid = service.create_context()["context_id"]
        result = service.execute_skill(
            "workflow.pick_and_place",
            {"object_id": "red_cube", "target_pose": {"$type": "Pose", "position": [0.5, 0, 0], "frame_id": "base"}},
            cid,
        )
        self.assertEqual(result["result"]["status"], "success", result.get("error"))
        trace = service.get_execution_trace(result["run_id"])
        steps = trace["steps"]
        self.assertGreater(len(steps), 1)
        root = [s for s in steps if s["parent"] is None]
        self.assertEqual(len(root), 1, "只有一个根步骤")
        root_index = root[0]["index"]
        children = [s for s in steps if s["parent"] == root_index]
        self.assertGreater(len(children), 0, "根步骤必须有子调用")
        # 每个 parent 引用必须指向更早出现的步骤
        indexes = [s["index"] for s in steps]
        for step in steps:
            if step["parent"] is not None:
                self.assertLess(step["parent"], step["index"])
                self.assertIn(step["parent"], indexes)


class TestContextSerialization(ServiceTestBase):
    def test_04_same_context_runs_serialized(self):
        """同一 Context 的多次执行必须串行（通过执行时间累加验证）。"""
        cid = self.new_context()
        # 用 workflow 作为较长任务：mock 模式下内部有 16 步
        from core import RobotModel
        from skills.perception.skills import build_mock_world_state

        def factory():
            return Backend(model=RobotModel.create_planar_arm(),
                           adapter=MockRobotAdapter(),
                           world=build_mock_world_state())
        service = SkillService(registry=self.registry,
                               execution_mode="mock", backend_factory=factory)
        mock_cid = service.create_context()["context_id"]
        payload = {"object_id": "red_cube",
                   "target_pose": {"$type": "Pose", "position": [0.5, 0, 0], "frame_id": "base"}}

        entry = service._entry(mock_cid)
        peak = {"active": 0}
        stop = threading.Event()

        def monitor():
            while not stop.is_set():
                with service._registry_lock:
                    peak["active"] = max(peak["active"], entry.active_runs)
                time.sleep(0.001)

        watcher = threading.Thread(target=monitor, daemon=True)
        watcher.start()
        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(lambda _: service.execute_skill(
                    "workflow.pick_and_place", payload, mock_cid), range(4)))
        finally:
            stop.set()
            watcher.join(timeout=2)

        self.assertEqual(peak["active"], 1,
                         "同一 Context 内同时活跃的执行数超过 1（未串行）")

    def test_05_different_contexts_execute_independently(self):
        """不同 Context 的执行互不阻塞。"""
        cids = [self.new_context() for _ in range(3)]
        barrier = threading.Barrier(3)
        results = []

        def worker(cid):
            barrier.wait(timeout=5)  # 三个线程同时到达才继续
            results.append(self.run_skill(cid))
            return cid

        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(worker, cid) for cid in cids]
            for f in as_completed(futures):
                f.result()
        self.assertEqual(len(results), 3)
        self.assertEqual(len({r["run_id"] for r in results}), 3)

    def test_06_one_context_lock_does_not_block_another(self):
        """持有一个 Context 的锁时，另一个 Context 仍可执行。"""
        slow_cid = self.new_context()
        fast_cid = self.new_context()
        entry = self.service._entry(slow_cid)
        acquired = threading.Event()

        def hold_lock():
            with entry.lock:
                acquired.set()
                time.sleep(0.3)

        holder = threading.Thread(target=hold_lock)
        holder.start()
        self.assertTrue(acquired.wait(timeout=2))
        started = time.perf_counter()
        result = self.run_skill(fast_cid)  # 不应被 slow_cid 的锁阻塞
        elapsed = time.perf_counter() - started
        holder.join(timeout=3)
        self.assertLess(elapsed, 0.25, "一个 Context 的锁阻塞了另一个 Context")
        self.assertEqual(result["result"]["status"], "success")


class TestCloseSemantics(ServiceTestBase):
    def test_07_close_waits_for_inflight_run(self):
        """关闭 Context 时不能遗留正在执行的任务。

        在 execute_skill 的锁内、active_runs 已加 1 之后注入 0.3s 延迟，
        使「正在执行」窗口可控可观测，避免因技能过快产生的观察竞态。
        """
        from unittest.mock import patch
        from robot_skill_mcp import catalog as catalog_module

        cid = self.new_context()
        entry = self.service._entry(cid)
        started = threading.Event()
        finished = threading.Event()
        errors = []
        delay_s = 0.3
        original_parameters = catalog_module.parameters

        def slow_parameters(meta):
            time.sleep(delay_s)  # 处于 entry.lock 内且 active_runs == 1
            return original_parameters(meta)

        def slow_run():
            started.set()
            try:
                self.run_skill(cid)
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)
            finally:
                finished.set()

        with patch.object(catalog_module, "parameters", slow_parameters):
            worker = threading.Thread(target=slow_run, daemon=True)
            worker.start()
            self.assertTrue(started.wait(timeout=2))
            deadline = time.time() + 5
            while entry.active_runs == 0:
                self.assertLess(time.time(), deadline,
                                f"执行未进入 per-context 锁; worker errors={errors}")
                time.sleep(0.001)
            # 此时确有一个 run 正在执行，close 必须等它结束
            started_close = time.perf_counter()
            closed = self.service.close_context(cid)
            close_elapsed = time.perf_counter() - started_close
            worker.join(timeout=3)

        self.assertEqual(closed["status"], "closed")
        self.assertTrue(finished.is_set(), "close 返回时执行应已完成")
        self.assertFalse(worker.is_alive())
        self.assertGreaterEqual(close_elapsed, delay_s * 0.5,
                                "close_context 未等待正在执行的任务")
        self.assertFalse(errors, f"worker 执行出错: {errors}")
        # 关闭后 run 记录必须被清理
        with self.assertRaises(LookupError):
            self.service.get_robot_state(cid)

    def test_08_closed_context_rejects_new_execution(self):
        cid = self.new_context()
        self.service.close_context(cid)
        with self.assertRaises(LookupError):
            self.run_skill(cid)


class TestDictThreadSafety(ServiceTestBase):
    def test_09_concurrent_run_creation_and_trace_reads(self):
        """并发创建 run 与读取 trace 不抛异常、不丢记录。"""
        cid = self.new_context()
        errors = []

        def producer(i):
            try:
                return self.run_skill(cid, inputs={"vector": [i, i + 1]})["run_id"]
            except Exception as exc:  # pragma: no cover
                errors.append(exc)
                return None

        with ThreadPoolExecutor(max_workers=6) as pool:
            run_ids = list(pool.map(producer, range(12)))
        self.assertFalse(errors, f"并发执行出错: {errors}")
        self.assertEqual(len(set(r for r in run_ids if r)), 12)

        def consumer(rid):
            try:
                return self.service.get_execution_trace(rid)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)
                return None

        with ThreadPoolExecutor(max_workers=6) as pool:
            traces = list(pool.map(consumer, run_ids))
        self.assertFalse(errors, f"并发读取出错: {errors}")
        self.assertEqual(len(traces), 12)
        for trace in traces:
            self.assertEqual(len(trace["steps"]), 1)


if __name__ == "__main__":
    unittest.main()
