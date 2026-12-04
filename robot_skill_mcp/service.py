"""One service per stdio connection. Only trusted host code supplies backends and skills."""
from copy import deepcopy
from dataclasses import dataclass
import time
from typing import Any
from uuid import uuid4

from core import RobotModel, SkillResult, ValidationError, WorldState
from core.exceptions import SkillLibraryError
from examples._setup import ALL_CLASSES
from runtime import SkillContext, SkillExecutor, SkillRegistry
from runtime.interfaces import RobotAdapter

from . import catalog
from .codec import decode, encode


class BackendUnavailable(SkillLibraryError):
    """This operation needs an observation or action backend."""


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


def unavailable(reason):
    return {"status": "unavailable", "error": {"code": "backend_unavailable", "message": reason}}


def failure(skill_id, exc, ctx):
    provenance = ctx.provenance()
    result = SkillResult.failure(skill_id, exc, source=provenance.result_source)
    result.provenance = provenance
    return result


class RecordingExecutor(SkillExecutor):
    """All nested workflow dispatches use this executor through SkillContext."""
    def __init__(self, registry, context):
        super().__init__(registry, context)
        self.steps = []
        self.stack = []

    def execute(self, skill_id, inputs=None, context=None, skip_dependency_check=False):
        ctx = context or self.context
        step = {"index": len(self.steps), "parent": self.stack[-1] if self.stack else None,
                "skill_id": skill_id, "inputs": encode(inputs or {})}
        self.steps.append(step)
        self.stack.append(step["index"])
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
            self.stack.pop()
        step.update(encode(result.to_dict()))
        return result


def default_registry():
    registry = SkillRegistry()
    for cls in ALL_CLASSES:
        registry.register(cls())
    return registry


class SkillService:
    def __init__(self, registry=None, *, execution_mode="offline", backend_factory=Backend):
        if execution_mode not in ("offline", "mock"):
            raise ValueError("Only offline and explicitly injected test mock backends are implemented")
        self.registry = default_registry() if registry is None else registry
        self.mode = execution_mode
        self.backend_factory = backend_factory
        self.contexts = {}
        self.runs = {}

    def list_skills(self, domain: str | None = None, level: str | None = None) -> dict[str, Any]:
        """List registered skills. Filter by domain (English or Chinese) and/or L1, L2, L3."""
        return {"skills": [catalog.summary(m) for m in catalog.select(self.registry, domain, level)]}

    def search_skills(self, query: str, domain: str | None = None) -> dict[str, Any]:
        """Rank registered skills by words in the name, identifier, description, scope and tags."""
        return {"skills": catalog.search(self.registry, query, domain)}

    def get_skill_metadata(self, skill_id: str) -> dict[str, Any]:
        """Read a skill's wire parameters, units, dependencies, constraints and call example."""
        return catalog.describe(self.registry, skill_id)

    def create_context(self) -> dict[str, Any]:
        """Allocate isolated working state. Use the returned ID for subsequent calls."""
        backend = self.backend_factory()
        adapter = backend.adapter
        if self.mode == "offline" and adapter is not None:
            raise ValidationError("Offline contexts cannot attach a RobotAdapter")
        if self.mode == "mock" and (adapter is None or adapter.source != "mock"):
            raise ValidationError("Test mode requires an explicitly supplied mock adapter")
        if adapter is not None and any(e.context.robot_adapter is adapter for e in self.contexts.values()):
            raise ValidationError("Context factory returned a shared adapter")
        world = deepcopy(backend.world)
        model = adapter.robot_model if adapter is not None else deepcopy(backend.model)
        ctx = OfflineContext(robot_model=model or RobotModel.create_planar_arm(), robot_adapter=adapter,
                             world_state=world, source=adapter.source if adapter else world.source if world else "mock")
        cid = str(uuid4())
        self.contexts[cid] = RecordingExecutor(self.registry, ctx)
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
            ),
        }

    def _executor(self, cid):
        if cid not in self.contexts:
            raise LookupError("Unknown or closed context_id")
        return self.contexts[cid]

    def close_context(self, context_id: str) -> dict[str, Any]:
        """Release the context and its in-memory run history."""
        self._executor(context_id)
        del self.contexts[context_id]
        self.runs = {rid: record for rid, record in self.runs.items() if record["context_id"] != context_id}
        return {"context_id": context_id, "status": "closed"}

    def execute_skill(self, skill_id: str, inputs: dict, context_id: str) -> dict[str, Any]:
        """Execute one registered skill. Read result.status and task outputs; use run_id to inspect nested calls."""
        executor = self._executor(context_id)
        rid = str(uuid4())
        executor.steps = []
        started = time.perf_counter()
        try:
            meta = self.registry.get(skill_id).metadata
            params = catalog.parameters(meta)
            if set(inputs) - params.keys():
                raise ValidationError("Unknown skill input; consult get_skill_metadata")
            args = {k: decode(v, params[k]["type_name"]) for k, v in inputs.items()}
            result = executor.execute(skill_id, args)
        except (ValueError, TypeError, KeyError, SkillLibraryError) as exc:
            if not isinstance(exc, SkillLibraryError):
                exc = ValidationError("Invalid JSON representation of skill input")
            result = failure(skill_id, exc, executor.context)
            result.execution_time_ms = (time.perf_counter() - started) * 1000
            executor.steps.append({"index": 0, "parent": None, "inputs": encode(inputs), **encode(result.to_dict())})
        payload = encode(result.to_dict())
        error = None
        if not result.success:
            codes = {"BackendUnavailable": "backend_unavailable", "SkillNotFoundError": "skill_not_found",
                     "DependencyError": "missing_dependency", "MissingSkillDependency": "missing_dependency",
                     "ValidationError": "validation_error", "ConfigurationError": "configuration_error"}
            error = {"code": codes.get(result.error_type, "execution_failed"),
                     "message": payload["error"] or result.status.value}
        self.runs[rid] = {"context_id": context_id, "run_id": rid, "steps": executor.steps}
        return {"run_id": rid, "context_id": context_id, "result": payload, "error": error}

    def get_robot_state(self, context_id: str) -> dict[str, Any]:
        """Read observed robot state, including pose, gripper and capabilities; unavailable without evidence."""
        ctx = self._executor(context_id).context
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
        ctx = self._executor(context_id).context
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
        if run_id not in self.runs:
            raise LookupError("Unknown run_id or context closed")
        return deepcopy(self.runs[run_id])
