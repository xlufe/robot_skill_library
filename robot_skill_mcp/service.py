"""One service per stdio connection. Only trusted host code supplies backends and skills."""
from collections import OrderedDict
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json
import threading
import time
from typing import Any
from uuid import uuid4

from core import RobotModel, SkillCategory, SkillResult, ValidationError, WorldState
from core.exceptions import SkillLibraryError, error_code_for, is_recoverable
from examples._setup import ALL_CLASSES
from runtime import SkillContext, SkillExecutor, SkillRegistry
from runtime.interfaces import RobotAdapter

from . import catalog
from .codec import decode, encode
from .diagnostics import (
    KINEMATICS_3D_SKILLS,
    build_execution_diagnostics,
    classify_failure_category,
    compact_diagnostics_for_budget,
)

PURE_CACHE_MAX_ENTRIES = 128
MAX_MCP_RESPONSE_CHARS = 11500
_NON_CACHEABLE_IK_STATUSES = frozenset({"TIMEOUT", "timeout"})


class BackendUnavailable(SkillLibraryError):
    """This operation needs an observation or action backend."""

    # offline 模式下机器人动作属于“当前环境不支持该操作”，而不是输入错误
    error_code = "UNSUPPORTED_OPERATION"
    recoverable = False


class OfflineContext(SkillContext):
    def require_adapter(self):
        if self.robot_adapter is None:
            raise BackendUnavailable("RobotAdapter unavailable in offline mode")
        return super().require_adapter()


@dataclass
class Backend:
    """Trusted context-factory result. The adapter is owned by one context."""
    model: RobotModel | None = None
    world: WorldState | None = None
    adapter: RobotAdapter | None = None


@dataclass
class ContextEntry:
    """Context 的生命周期与并发控制。

    lock: 每个 Context 独立的可重入锁，保证同一 Context 的（机器人）动作串行，
          不同 Context 之间不互相阻塞。
    closed: 关闭标志，close_context 后拒绝新执行并在执行完成后清理。
    pure_cache: 仅限当前 Context 内的纯计算结果 LRU 缓存（关闭 Context 时清空，
                不跨 Context/场景复用，不缓存含副作用或依赖动态状态的技能）。
    """
    executor: "RecordingExecutor"
    lock: threading.RLock = field(default_factory=threading.RLock)
    closed: bool = False
    active_runs: int = 0
    pure_cache: OrderedDict[str, dict[str, Any]] = field(default_factory=OrderedDict)


def unavailable(reason):
    return {"status": "unavailable", "error": {"code": "backend_unavailable", "message": reason}}


def failure(skill_id, exc, ctx):
    provenance = ctx.provenance()
    result = SkillResult.failure(skill_id, exc, source=provenance.result_source)
    result.provenance = provenance
    return result


@dataclass
class RunRecorder:
    """单次 run 的独立执行记录。每个 run_id 一个实例，互不共享。"""
    steps: list[dict[str, Any]] = field(default_factory=list)
    stack: list[int] = field(default_factory=list)

    def snapshot(self) -> list[dict[str, Any]]:
        """返回深拷贝快照，防止后续 run 或并发写污染已保存的 Trace。"""
        return deepcopy(self.steps)


# ContextVar 保证同一执行线程内的嵌套调用（复合技能）共享当前 run 的 recorder，
# 而不同线程/不同 run 自动隔离，无需修改 SkillExecutor 核心算法。
_current_recorder: ContextVar[RunRecorder | None] = ContextVar(
    "mcp_current_recorder", default=None
)


class RecordingExecutor(SkillExecutor):
    """All nested workflow dispatches use this executor through SkillContext.

    steps/stack 不再持有 executor 级共享状态；每次 run 通过 ContextVar 注入
   独立的 RunRecorder，嵌套调用自动继承，保证父子调用关系与 Trace 隔离。
    """
    def execute(self, skill_id, inputs=None, context=None, skip_dependency_check=False):
        ctx = context or self.context
        recorder = _current_recorder.get()
        token = None
        if recorder is None:
            # 兼容直接在 executor 上调用（非 service.run）：创建一次性 recorder
            recorder = RunRecorder()
            token = _current_recorder.set(recorder)
        try:
            step = {
                "index": len(recorder.steps),
                "parent": recorder.stack[-1] if recorder.stack else None,
                "skill_id": skill_id,
                "inputs": encode(inputs or {}),
            }
            recorder.steps.append(step)
            recorder.stack.append(step["index"])
            start = time.perf_counter()
            try:
                meta = self.registry.get(skill_id).metadata
                if (meta.implementation_type == "controller" or "robot_adapter" in meta.required_state):
                    ctx.require_adapter()
                if meta.implementation_type == "mock" and (ctx.world_state is None or not ctx.world_state.valid):
                    raise BackendUnavailable("Valid world snapshot unavailable")
                result = super().execute(skill_id, inputs, ctx, skip_dependency_check)
            except SkillLibraryError as exc:
                result = failure(skill_id, exc, ctx)
                result.execution_time_ms = (time.perf_counter() - start) * 1000
            finally:
                recorder.stack.pop()
            step.update(encode(result.to_dict()))
            return result
        finally:
            if token is not None:
                _current_recorder.reset(token)


def default_registry():
    registry = SkillRegistry()
    for cls in ALL_CLASSES:
        registry.register(cls())
    return registry


class SkillService:
    def __init__(
        self,
        registry=None,
        *,
        execution_mode="offline",
        backend_factory=Backend,
        enable_pure_cache: bool = True,
    ):
        if execution_mode not in ("offline", "mock", "simulation"):
            raise ValueError(
                "Only offline, explicitly injected mock and MuJoCo simulation backends are implemented")
        self.registry = default_registry() if registry is None else registry
        self.mode = execution_mode
        self.backend_factory = backend_factory
        self.enable_pure_cache = bool(enable_pure_cache)
        self.contexts: dict[str, ContextEntry] = {}
        self.runs: dict[str, dict[str, Any]] = {}
        # 仅保护 contexts/runs 字典的读写（短临界区），不覆盖技能执行，
        # 避免一个 Context 的锁阻塞其他 Context。
        self._registry_lock = threading.RLock()

    def list_skills(self, domain: str | None = None, level: str | None = None) -> dict[str, Any]:
        """List registered skills. Filter by domain (English or Chinese) and/or L1, L2, L3."""
        return {"skills": [catalog.summary(m) for m in catalog.select(self.registry, domain, level)]}

    def search_skills(self, query: str | None = None, category: str | None = None,
                      top_k: int = 10, domain: str | None = None) -> dict[str, Any]:
        """Rank skills by relevance over skill_id/name/description/tags; filter by category; top_k.

        query 为空时：有 category 则只按 category 过滤（category_only），否则明确报错，
        不会默认返回全部技能；无匹配时返回空 skills 与 match_mode='no_match'。
        """
        return catalog.search(
            self.registry,
            query,
            category=category or domain,
            top_k=top_k,
            execution_mode=self.mode,
        )

    def get_skill_metadata(self, skill_id: str, mode: str = "full") -> dict[str, Any]:
        """Read one skill contract. mode='full' (default) or 'compact' (short read)."""
        return catalog.describe(self.registry, skill_id, mode=mode, execution_mode=self.mode)

    def create_context(self) -> dict[str, Any]:
        """Allocate isolated working state. Use the returned ID for subsequent calls."""
        backend = self.backend_factory()
        adapter = backend.adapter
        if self.mode == "offline" and adapter is not None:
            raise ValidationError("Offline contexts cannot attach a RobotAdapter")
        if self.mode == "mock" and (adapter is None or adapter.source != "mock"):
            raise ValidationError("Test mode requires an explicitly supplied mock adapter")
        if self.mode == "simulation" and (adapter is None or adapter.source != "simulation"):
            raise ValidationError(
                "Simulation mode requires an explicitly supplied simulation adapter")
        with self._registry_lock:
            if adapter is not None and any(
                e.executor.context.robot_adapter is adapter
                for e in self.contexts.values() if not e.closed
            ):
                raise ValidationError("Context factory returned a shared adapter")
        world = deepcopy(backend.world)
        model = adapter.robot_model if adapter is not None else deepcopy(backend.model)
        ctx = OfflineContext(robot_model=model or RobotModel.create_planar_arm(), robot_adapter=adapter,
                             world_state=world, source=adapter.source if adapter else world.source if world else "mock")
        cid = str(uuid4())
        entry = ContextEntry(executor=RecordingExecutor(self.registry, ctx))
        with self._registry_lock:
            self.contexts[cid] = entry
        # Distinguish an offline computation model from an actually connected robot.
        # A default mock_planar_arm is a model, NOT a connected hardware backend.
        connected = adapter is not None
        available_backends = ["computation"]
        if connected:
            available_backends.append(adapter.source)
        return {
            "context_id": cid,
            "execution_mode": self.mode,
            "model": ctx.robot_model.name,
            "model_role": "offline_computation_model" if not connected else "connected_robot_model",
            "robot_connected": connected,
            "connected_robot": None if not connected else {
                "adapter_type": type(adapter).__name__, "source": adapter.source,
            },
            "available_execution_backends": available_backends,
            "notice": (
                "No robot is connected; the default model is for offline computation only."
                if not connected else
                "A mock backend is explicitly injected for testing; this is not real hardware."
                if adapter.source == "mock" else
                "A MuJoCo simulation backend is explicitly injected; results are simulation, "
                "not real hardware."
            ),
        }

    def _entry(self, cid):
        """Get a live ContextEntry; closed contexts are not usable."""
        with self._registry_lock:
            entry = self.contexts.get(cid)
            if entry is None or entry.closed:
                raise LookupError("Unknown or closed context_id")
            return entry

    def close_context(self, context_id: str) -> dict[str, Any]:
        """Mark closed, wait for in-flight runs to finish, then purge run history."""
        with self._registry_lock:
            entry = self.contexts.get(context_id)
            if entry is None or entry.closed:
                raise LookupError("Unknown or closed context_id")
            entry.closed = True  # reject new executions immediately
        # Wait for any in-flight run on this context, without holding the
        # global registry lock (other contexts remain usable).
        with entry.lock:
            entry.pure_cache.clear()
        with self._registry_lock:
            self.contexts.pop(context_id, None)
            for rid in [rid for rid, rec in self.runs.items()
                        if rec["context_id"] == context_id]:
                del self.runs[rid]
        return {"context_id": context_id, "status": "closed"}

    @staticmethod
    def _is_pure_cacheable_skill(meta) -> bool:
        impl = getattr(meta.implementation_type, "value", str(meta.implementation_type))
        return (
            meta.category == SkillCategory.COMMON
            and impl in ("function", "solver")
            and not meta.required_state
            and not meta.skill_dependencies
        )

    @staticmethod
    def _pure_cache_key(skill_id: str, args: dict[str, Any], context_model: RobotModel | None) -> str:
        payload: dict[str, Any] = {"skill_id": skill_id, "args": encode(args)}
        if "robot_model" not in args and context_model is not None:
            payload["context_model"] = encode(context_model)
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    @staticmethod
    def _is_cacheable_result(result: SkillResult) -> bool:
        if not result.success:
            return False
        outputs = result.outputs if isinstance(result.outputs, dict) else {}
        if outputs.get("budget_exhausted") is True:
            return False
        if outputs.get("status") in _NON_CACHEABLE_IK_STATUSES:
            return False
        return True

    def execute_skill(self, skill_id: str, inputs: dict, context_id: str) -> dict[str, Any]:
        """Execute one registered skill. Read result.status, diagnostics and task outputs; use run_id to inspect nested calls.

        Same-context runs are serialized by the context's own lock; different
        contexts execute independently. Each run owns an isolated RunRecorder.
        """
        entry = self._entry(context_id)
        executor = entry.executor
        rid = str(uuid4())
        recorder = RunRecorder()
        started = time.perf_counter()
        raw_inputs = inputs if isinstance(inputs, dict) else {}
        meta = None
        decoded_args: dict[str, Any] | None = None
        cache_hit = False
        ik_constraint_report: dict[str, Any] | None = None

        with entry.lock:
            # Re-check after acquiring the lock: close_context may have run
            # while this thread was waiting.
            with self._registry_lock:
                if entry.closed or self.contexts.get(context_id) is not entry:
                    raise LookupError("Context closed while waiting for execution")
                entry.active_runs += 1
            try:
                token = _current_recorder.set(recorder)
                try:
                    if not isinstance(inputs, dict):
                        raise ValidationError("inputs 必须为 JSON 对象")
                    meta = self.registry.get(skill_id).metadata
                    params = catalog.parameters(meta)
                    extensions = catalog.skill_extensions(meta)
                    allowed_inputs = set(params.keys()) | set(extensions.keys())
                    unknown_inputs = sorted(set(inputs) - allowed_inputs)
                    if unknown_inputs:
                        raise ValidationError(
                            f"Unknown skill input(s): {', '.join(unknown_inputs)}; consult get_skill_metadata",
                            unknown_inputs=unknown_inputs,
                            allowed_inputs=sorted(allowed_inputs),
                        )
                    if skill_id in KINEMATICS_3D_SKILLS and isinstance(inputs.get("target_pose"), dict):
                        raw_frame = inputs["target_pose"].get("frame_id")
                        if not isinstance(raw_frame, str) or not raw_frame.strip():
                            raise ValidationError(
                                "target_pose 缺少显式 frame_id；三维运动学禁止用默认坐标系冒充目标坐标系",
                                field="target_pose.frame_id",
                            )
                    decoded_args = {}
                    for k, v in inputs.items():
                        expected_type = params[k]["type_name"] if k in params else None
                        decoded_args[k] = decode(v, expected_type, path=k)

                    cache_key = None
                    if self.enable_pure_cache and self._is_pure_cacheable_skill(meta):
                        cache_key = self._pure_cache_key(
                            skill_id, decoded_args, executor.context.robot_model
                        )
                        cached = entry.pure_cache.get(cache_key)
                        if cached is not None:
                            entry.pure_cache.move_to_end(cache_key)
                            result = deepcopy(cached["result"])
                            ik_constraint_report = deepcopy(cached.get("ik_constraint_report"))
                            result.timestamp = time.time()
                            result.execution_time_ms = (time.perf_counter() - started) * 1000
                            cache_hit = True
                            recorder.steps.append({
                                "index": 0, "parent": None, "skill_id": skill_id,
                                "inputs": encode(decoded_args), "cache_hit": True,
                                **encode(result.to_dict()),
                            })
                    if not cache_hit:
                        executor.context.set("_last_ik_constraint_report", None)
                        result = executor.execute(skill_id, decoded_args)
                        if skill_id == "common.kinematics.inverse_kinematics_3d":
                            ik_constraint_report = deepcopy(
                                executor.context.get("_last_ik_constraint_report")
                            )
                        if cache_key is not None and self._is_cacheable_result(result):
                            entry.pure_cache[cache_key] = {
                                "result": deepcopy(result),
                                "ik_constraint_report": deepcopy(ik_constraint_report),
                            }
                            entry.pure_cache.move_to_end(cache_key)
                            while len(entry.pure_cache) > PURE_CACHE_MAX_ENTRIES:
                                entry.pure_cache.popitem(last=False)
                except (ValueError, TypeError, KeyError, SkillLibraryError) as exc:
                    if not isinstance(exc, SkillLibraryError):
                        exc = ValidationError("Invalid JSON representation of skill input")
                    result = failure(skill_id, exc, executor.context)
                    result.execution_time_ms = (time.perf_counter() - started) * 1000
                    recorder.steps.append({
                        "index": 0, "parent": None, "inputs": encode(raw_inputs),
                        **encode(result.to_dict()),
                    })
                finally:
                    _current_recorder.reset(token)
            finally:
                with self._registry_lock:
                    entry.active_runs -= 1

        payload = encode(result.to_dict())
        error = None
        if not result.success:
            # 兼容字段 code 保留旧值；error_code 为统一错误码规范（7 类之一）；
            # failure_category 显式区分 6 类失败原因。
            codes = {"BackendUnavailable": "backend_unavailable", "SkillNotFoundError": "skill_not_found",
                     "DependencyError": "missing_dependency", "MissingSkillDependency": "missing_dependency",
                     "ValidationError": "validation_error", "ConfigurationError": "configuration_error",
                     "RobotAdapterError": "backend_error"}
            legacy_code = codes.get(result.error_type, "execution_failed")
            error = {
                "error_code": result.error_code or "INTERNAL_ERROR",
                "failure_category": classify_failure_category(result),
                "message": payload["error"] or result.status.value,
                "details": dict(result.error_details or {}),
                "skill_id": skill_id,
                "recoverable": bool(result.recoverable),
                "code": legacy_code,
            }

        diagnostics = build_execution_diagnostics(
            skill_id=skill_id,
            meta=meta,
            raw_inputs=raw_inputs,
            decoded_args=decoded_args,
            result=result,
            context_model=executor.context.robot_model,
            execution_mode=self.mode,
            cache_hit=cache_hit,
            ik_constraint_report=ik_constraint_report,
        )

        # Store an independent snapshot; future runs cannot mutate this trace.
        with self._registry_lock:
            if not entry.closed:
                self.runs[rid] = {
                    "context_id": context_id, "run_id": rid,
                    "steps": recorder.snapshot(),
                }
        response = {
            "run_id": rid,
            "context_id": context_id,
            "result": payload,
            "error": error,
            "diagnostics": diagnostics,
        }
        return compact_diagnostics_for_budget(response, max_chars=MAX_MCP_RESPONSE_CHARS)

    def get_robot_state(self, context_id: str) -> dict[str, Any]:
        """Read observed robot state, including pose, gripper and capabilities; unavailable without evidence."""
        ctx = self._entry(context_id).executor.context
        if ctx.robot_adapter is not None:
            state = ctx.robot_adapter.get_robot_state()
        elif ctx.world_state is not None and ctx.world_state.valid:
            state = ctx.world_state.robot_state
        else:
            return unavailable("No RobotAdapter or robot snapshot")
        if state is None or not state.is_valid():
            return unavailable("Robot observation invalid")
        return {"status": "available", "robot_state": encode(state), "capabilities": encode(ctx.robot_model.capabilities)}

    def get_world_state(self, context_id: str) -> dict[str, Any]:
        """Read observed world objects and their frame, size, pose, source and observation timestamp."""
        ctx = self._entry(context_id).executor.context
        world = ctx.world_state
        if world is None or not world.valid:
            return unavailable("No valid world snapshot")
        payload = encode(world)
        adapter = ctx.robot_adapter
        if adapter is not None and hasattr(adapter, "list_objects"):
            payload["objects"] = {oid: encode(adapter.get_object(oid)) for oid in adapter.list_objects()}
            payload["robot_state"] = encode(adapter.get_robot_state())
        return {"status": "available", "world_state": payload}

    def get_execution_trace(self, run_id: str) -> dict[str, Any]:
        """Return snapshots of each actual executor call in start order, with parent indexes and provenance."""
        with self._registry_lock:
            record = self.runs.get(run_id)
            if record is None:
                raise LookupError("Unknown run_id or context closed")
            return deepcopy(record)
