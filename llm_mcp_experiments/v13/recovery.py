"""v1.3 恢复状态机：把“诊断/查询/决策”与“真正恢复动作”分开计数。

设计目标（对应 v1.3 任务书第 2 节）：

- 诊断技能、Trace 查询、决策技能不计入恢复次数；
- 只有真正执行的 retry/replan 恢复动作才消耗恢复预算；
- 与当前失败无关的技能即使成功，也不能清除待处理失败；
- 恢复预算在调用前强制生效，超限返回结构化 ``RECOVERY_LIMIT_REACHED``；
- 恢复后的任务结果仍必须由独立 Oracle 验证（``mark_validated``），
  状态机自身不会把“恢复动作成功”当作任务成功。

本模块只做纯状态管理，不依赖 MCP/LLM，便于确定性测试。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# 技能分类
# ---------------------------------------------------------------------------

DECISION_PREFIX = "decision."
DIAGNOSTIC_SKILLS: frozenset[str] = frozenset({
    "feedback.diagnose_failure",
    "feedback.compare_scene_changes",
    "feedback.detect_collision_event",
})
VALIDATION_SKILLS: frozenset[str] = frozenset({
    "feedback.verify_target_pose",
    "feedback.verify_grasp",
    "feedback.verify_placement",
    "feedback.verify_stack",
    "feedback.verify_lift",
    "feedback.verify_insertion",
    "feedback.evaluate_task_success",
})


def classify_skill(skill_id: str) -> str:
    """返回 decision / diagnostic / validation / action 之一。"""
    if skill_id.startswith(DECISION_PREFIX):
        return "decision"
    if skill_id in DIAGNOSTIC_SKILLS:
        return "diagnostic"
    if skill_id in VALIDATION_SKILLS or skill_id.startswith("common.verification."):
        return "validation"
    return "action"


# ---------------------------------------------------------------------------
# 事件与状态
# ---------------------------------------------------------------------------

RECOVERY_ACTIONS = frozenset({"retry", "replan"})

STATE_RUNNING = "running"
STATE_FAILURE_PENDING = "failure_pending"
STATE_DIAGNOSING = "diagnosing"
STATE_RECOVERING = "recovering"
STATE_RECOVERED_PENDING_ORACLE = "recovered_pending_oracle"
STATE_RECOVERED = "recovered"
STATE_FAILED = "failed"
STATE_EXHAUSTED = "exhausted"
STATE_ABORTED = "aborted"


@dataclass
class FailureInfo:
    skill_id: str
    inputs: dict[str, Any] = field(default_factory=dict)
    error_code: str = ""
    message: str = ""
    run_id: str | None = None
    context_id: str | None = None
    sequence: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id,
            "error_code": self.error_code,
            "message": self.message,
            "run_id": self.run_id,
            "context_id": self.context_id,
            "sequence": self.sequence,
        }


@dataclass
class RecoveryAttempt:
    index: int
    action: str  # retry / replan
    decision_skill: str = ""
    reason: str = ""
    steps: list[str] = field(default_factory=list)
    outcome: str = "started"
    validation_skill: str = ""
    validated: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "action": self.action,
            "decision_skill": self.decision_skill,
            "reason": self.reason,
            "steps": list(self.steps),
            "outcome": self.outcome,
            "validation_skill": self.validation_skill,
            "validated": self.validated,
        }


def _execution_succeeded(payload: Any) -> bool:
    if not isinstance(payload, dict):
        return False
    if payload.get("status") == "error" or payload.get("error"):
        return False
    result = payload.get("result")
    if isinstance(result, dict):
        return result.get("status") == "success"
    return False


def _error_info(payload: Any) -> tuple[str, str]:
    if not isinstance(payload, dict):
        return "INVALID_RESPONSE", "non-dict payload"
    error = payload.get("error") or {}
    result = payload.get("result") or {}
    if not error and isinstance(result, dict):
        error = result.get("error") or {}
    if isinstance(error, dict):
        return (
            str(error.get("error_code") or error.get("code") or "EXECUTION_FAILED"),
            str(error.get("message") or ""),
        )
    return "EXECUTION_FAILED", str(error)


def _run_id(payload: Any) -> str | None:
    return payload.get("run_id") if isinstance(payload, dict) else None


def _context_id(payload: Any) -> str | None:
    return payload.get("context_id") if isinstance(payload, dict) else None


class RecoveryStateMachine:
    """单个任务的恢复状态与预算。"""

    def __init__(self, max_recovery_attempts: int = 2) -> None:
        if max_recovery_attempts < 0:
            raise ValueError("max_recovery_attempts 不能为负")
        self.max_recovery_attempts = int(max_recovery_attempts)
        self.state = STATE_RUNNING
        self.pending_failure: FailureInfo | None = None
        self.attempts: list[RecoveryAttempt] = []
        self.events: list[dict[str, Any]] = []
        self._pending_action: str | None = None
        self._current_attempt: RecoveryAttempt | None = None
        self._sequence = 0

    # ---- 只读视图 ----

    @property
    def recovery_attempts(self) -> int:
        return len(self.attempts)

    @property
    def recovery_limit_hit(self) -> bool:
        return self.state == STATE_EXHAUSTED or self.recovery_attempts >= self.max_recovery_attempts

    @property
    def budget_remaining(self) -> int:
        return max(0, self.max_recovery_attempts - self.recovery_attempts)

    def _emit(self, kind: str, skill_id: str = "", **detail: Any) -> None:
        self._sequence += 1
        self.events.append({
            "sequence": self._sequence,
            "kind": kind,
            "skill_id": skill_id,
            "state": self.state,
            **detail,
        })

    # ---- 查询类调用（不计数） ----

    def on_trace_query(self, run_id: str | None = None) -> None:
        self._emit("trace_query", run_id=run_id)

    def on_search_or_metadata(self, tool: str, detail: str = "") -> None:
        self._emit("discovery", detail=f"{tool}:{detail}")

    # ---- 决策 ----

    def on_decision_result(self, skill_id: str, payload: Any) -> str:
        """记录 decision.* 结果，不消耗预算。返回 action（retry/replan/abort/unknown）。"""
        result = payload.get("result") if isinstance(payload, dict) else None
        outputs = (result or {}).get("outputs") if isinstance(result, dict) else None
        action = str((outputs or {}).get("action", "")).lower() if isinstance(outputs, dict) else ""
        reason = str((outputs or {}).get("reason", "")) if isinstance(outputs, dict) else ""
        self._emit("decision", skill_id, action=action, reason=reason)
        if action in RECOVERY_ACTIONS:
            self._pending_action = action
            self.state = STATE_RECOVERING
        elif action == "abort":
            self.state = STATE_ABORTED
        return action

    # ---- 执行前预算检查 ----

    def before_execute(self, skill_id: str) -> dict | None:
        """返回 denial dict 表示必须拒绝；None 表示允许执行。"""
        kind = classify_skill(skill_id)
        if kind in ("decision", "diagnostic", "validation"):
            return None
        if self.pending_failure is None:
            return None
        is_recovery = (
            self._pending_action in RECOVERY_ACTIONS
            or skill_id == self.pending_failure.skill_id
        )
        if not is_recovery:
            return None
        if self.recovery_attempts >= self.max_recovery_attempts:
            self.state = STATE_EXHAUSTED
            self._emit("recovery_denied", skill_id)
            return {
                "error_code": "RECOVERY_LIMIT_REACHED",
                "message": "恢复尝试次数已达上限，必须停止并报告失败",
                "max_recovery_attempts": self.max_recovery_attempts,
            }
        return None

    # ---- 执行结果 ----

    def on_execution_result(self, skill_id: str, inputs: dict[str, Any], payload: Any,
                            *, execution_index: int | None = None) -> str:
        """处理一次 execute_skill 结果，返回本次调用的分类标签。"""
        kind = classify_skill(skill_id)
        success = _execution_succeeded(payload)
        error_code, message = _error_info(payload)
        if kind == "decision":
            self.on_decision_result(skill_id, payload)
            return "decision"
        if kind == "diagnostic":
            self._emit("diagnostic", skill_id, success=success,
                       error_code=error_code, execution_index=execution_index)
            if self.pending_failure is not None:
                self.state = STATE_DIAGNOSING
            return "diagnostic"
        if kind == "validation":
            self._emit("validation", skill_id, success=success,
                       error_code=error_code, execution_index=execution_index)
            if self.pending_failure is not None and self.attempts:
                attempt = self.attempts[-1]
                attempt.validation_skill = skill_id
                attempt.validated = success
                self.state = STATE_RECOVERED if success else STATE_FAILURE_PENDING
            return "validation"

        if self.pending_failure is None:
            if success:
                self.state = STATE_RUNNING
                self._emit("success", skill_id, execution_index=execution_index)
                return "normal_success"
            self.pending_failure = FailureInfo(
                skill_id=skill_id,
                inputs=dict(inputs or {}),
                error_code=error_code,
                message=message,
                run_id=_run_id(payload),
                context_id=_context_id(payload),
                sequence=self._sequence + 1,
            )
            self.state = STATE_FAILURE_PENDING
            self._emit("failure", skill_id, error_code=error_code,
                       execution_index=execution_index)
            return "failure"

        is_recovery = (
            self._pending_action in RECOVERY_ACTIONS
            or skill_id == self.pending_failure.skill_id
        )
        if not is_recovery:
            # 无关技能：成功/失败都不能清除待处理失败。
            self._emit("unrelated", skill_id, success=success,
                       error_code=error_code, execution_index=execution_index)
            return "unrelated_success" if success else "unrelated_failure"

        if self._current_attempt is None:
            self._current_attempt = RecoveryAttempt(
                index=len(self.attempts) + 1,
                action=self._pending_action or "retry",
            )
            self.attempts.append(self._current_attempt)
        attempt = self._current_attempt
        attempt.steps.append(skill_id)
        if success:
            attempt.outcome = "executed_success_pending_oracle"
            self.state = STATE_RECOVERED_PENDING_ORACLE
            self._emit("recovery_step_success", skill_id,
                       attempt=attempt.index, execution_index=execution_index)
        else:
            attempt.outcome = "failed"
            self._current_attempt = None
            self._pending_action = None
            self.state = STATE_FAILURE_PENDING
            self._emit("recovery_step_failed", skill_id,
                       attempt=attempt.index, error_code=error_code,
                       execution_index=execution_index)
        return "recovery"

    # ---- 独立验证 ----

    def mark_validated(self, ok: bool, *, source: str = "oracle") -> None:
        """由独立 Oracle 调用；恢复动作成功本身不等于任务成功。"""
        self._emit("oracle_validation", source=source, ok=bool(ok))
        if self.pending_failure is None:
            return
        if self.attempts:
            self.attempts[-1].validated = bool(ok)
        self.state = STATE_RECOVERED if ok else STATE_FAILED

    def snapshot(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "max_recovery_attempts": self.max_recovery_attempts,
            "recovery_attempts": self.recovery_attempts,
            "budget_remaining": self.budget_remaining,
            "recovery_limit_hit": self.recovery_limit_hit,
            "pending_failure": self.pending_failure.to_dict() if self.pending_failure else None,
            "attempts": [item.to_dict() for item in self.attempts],
            "events": list(self.events),
        }


__all__ = [
    "RecoveryStateMachine", "FailureInfo", "RecoveryAttempt", "classify_skill",
    "DIAGNOSTIC_SKILLS", "VALIDATION_SKILLS", "RECOVERY_ACTIONS",
    "STATE_RUNNING", "STATE_FAILURE_PENDING", "STATE_DIAGNOSING", "STATE_RECOVERING",
    "STATE_RECOVERED_PENDING_ORACLE", "STATE_RECOVERED", "STATE_FAILED",
    "STATE_EXHAUSTED", "STATE_ABORTED",
]
