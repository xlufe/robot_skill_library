"""runtime.executor.context — 技能执行上下文。

来源一致性（P0-C）：若存在 RobotAdapter，context.source 必须与其一致，
否则拒绝构造，避免 Mock 执行被标记为 hardware。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from core.types import RobotModel
from core.states import WorldState
from core.skill_result import Provenance
from core.exceptions import SkillLibraryError, ConfigurationError
from runtime.interfaces import RobotAdapter


@dataclass
class SkillContext:
    """跨技能共享的执行上下文：机器人适配器、世界状态、中间数据、日志。"""
    robot_adapter: RobotAdapter | None = None
    robot_model: RobotModel | None = None
    world_state: WorldState | None = None
    source: str = "mock"
    data: dict[str, Any] = field(default_factory=dict)
    logs: list[str] = field(default_factory=list)
    executor: Any = None  # 由 SkillExecutor 注入，供复合技能调用底层技能
    task_simulator: Any = None  # 可选的独立任务级状态模拟器（非机器人运动学执行）

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("task_simulator", "robot_adapter"):
            simulator = value if name == "task_simulator" else self.task_simulator
            adapter = value if name == "robot_adapter" else self.robot_adapter
            if simulator is not None and adapter is not None and adapter.source != "mock":
                raise ConfigurationError("任务级状态模拟器只能与 mock 适配器共用上下文")
        super().__setattr__(name, value)

    def __post_init__(self) -> None:
        if self.source not in ("mock", "simulation", "hardware"):
            raise SkillLibraryError("context.source 必须为 mock / simulation / hardware")
        if self.robot_model is None and self.robot_adapter is not None:
            self.robot_model = self.robot_adapter.robot_model

        # 来源一致性：Adapter 来源具有最高优先级
        if self.robot_adapter is not None:
            adapter_source = self.robot_adapter.source
            if self.source != adapter_source:
                raise ConfigurationError(
                    "Context source 与 RobotAdapter source 不一致，拒绝执行",
                    context_source=self.source, adapter_source=adapter_source,
                )

        # 世界状态来源可追溯：若显式提供且不一致则拒绝
        if self.world_state is not None and self.world_state.source != self.source:
            raise ConfigurationError(
                "WorldState 来源与 Context 不一致，拒绝执行",
                world_state_source=self.world_state.source, context_source=self.source,
            )

        # 将世界状态物体绑定到 Mock Adapter（共享同一批 ObjectState 引用）
        if (self.robot_adapter is not None and self.world_state is not None
                and hasattr(self.robot_adapter, "set_objects")):
            self.robot_adapter.set_objects(self.world_state.objects)

    def effective_source(self) -> str:
        """兼容 SkillResult.source；上下文标签不能证明实际发生了硬件执行。"""
        if self.task_simulator is not None or self.robot_adapter is None:
            return "mock"
        return self.robot_adapter.source

    def provenance(self, metadata=None, outputs: dict | None = None) -> Provenance:
        """输出中的 source 描述观察；控制器记录适配器后端，组合程序记录编排计算。"""
        adapter = self.robot_adapter
        adapter_source = adapter.source if adapter is not None else "none"
        outputs = outputs or {}
        observation = outputs.get("source", "none")
        task_simulated = outputs.get("execution_mode") == "task_state_simulation"
        if observation != "none" and observation != ("mock" if task_simulated else self.source):
            raise ConfigurationError("技能观察来源与上下文不一致", observation_source=observation,
                                     context_source=self.source)
        if task_simulated:
            if self.task_simulator is None:
                raise ConfigurationError("任务级模拟需要 TaskStateSimulator")
            return Provenance(
                execution_source="mock", execution_mode="task_state_simulation",
                observation_source="mock",
                adapter_type=type(adapter).__name__ if adapter is not None else "none",
                adapter_source=adapter_source,
                validation_environment="task_state_simulation",
            )
        if (metadata is not None and adapter is not None
                and metadata.implementation_type == "controller"):
            environment = {"mock": "mock_scene", "simulation": "simulation",
                           "hardware": "hardware"}[adapter_source]
            return Provenance(
                execution_source=adapter_source, execution_mode="adapter",
                observation_source=observation,
                adapter_type=type(adapter).__name__,
                adapter_source=adapter_source,
                validation_environment=environment,
            )
        # 计算类技能统一使用 Provenance.computation()：执行来源是 computation，
        # 验证环境必须是 offline；Mock 只作为 observation/adapter 来源保留。
        return Provenance.computation(
            observation_source=observation,
            adapter_type=type(adapter).__name__ if adapter is not None else "none",
            adapter_source=adapter_source,
        )

    def bind_executor(self, executor: Any) -> None:
        """由 SkillExecutor 在执行时注入，防止错误 executor。"""
        self.executor = executor

    def set(self, key: str, value: Any) -> None:
        self.data[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def log(self, message: str) -> None:
        self.logs.append(message)

    def require_adapter(self) -> RobotAdapter:
        if self.robot_adapter is None:
            raise SkillLibraryError("上下文缺少机器人适配器")
        return self.robot_adapter

    def require_model(self) -> RobotModel:
        if self.robot_model is None:
            raise SkillLibraryError("上下文缺少机器人模型")
        return self.robot_model

    def require_executor(self) -> Any:
        if self.executor is None:
            raise SkillLibraryError("上下文缺少技能执行器，复合技能无法调用底层技能")
        return self.executor
