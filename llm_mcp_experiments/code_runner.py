"""隔离执行环境：在独立子进程中运行 LLM 生成的 Python 代码。

隔离边界（best-effort，**不是**操作系统级安全沙箱）：
- 每次执行使用独立临时工作目录，子进程 cwd 指向该目录；
- 子进程环境变量采用白名单，不继承 API Key、凭据文件路径、用户目录变量；
- A 组不注入项目路径、SkillClient 路径与任何 RSL_* 配置；
- B 组只注入 SkillClient 必需配置（实验目录、RSL_PROJECT_ROOT/RSL_PYTHON/
  RSL_CALL_LOG、可选 YAML shim），不把项目根加入生成代码的 sys.path；
- 代码层所有 MCP 工具调用由 SkillClient 统一写入 RSL_CALL_LOG（_call_tool 层），
  执行器读取完整调用日志，返回 tool_calls（全部工具）与 skill_calls（execute_skill 子集）；
- 保留执行超时（默认 180s，可由 RSL_EXPERIMENT_CODE_TIMEOUT 覆盖）；
- 捕获并截断 stdout/stderr，避免日志膨胀。

由于没有 OS 级隔离（无容器/虚拟机/权限降级），生成代码仍可能访问文件系统；
本模块只提供上述进程级约束，不声称是安全沙箱。
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

from .config import CODE_TIMEOUT_S, EXPERIMENT_ROOT, PYTHON_EXE, execution_environment


def _call_log_result(path: Path) -> dict:
    """返回代码层调用日志（全部工具调用 + execute_skill 子集）。"""
    calls = _read_call_log(path)
    return {
        "tool_calls": calls,
        "skill_calls": [call for call in calls if _is_execute_call(call)],
    }


def run_generated_code(
    code: str,
    task_id: str,
    *,
    allow_skill_client: bool,
    timeout_s: float | None = None,
) -> dict:
    """把生成代码写入临时目录并在隔离子进程中执行。"""
    timeout = CODE_TIMEOUT_S if timeout_s is None else timeout_s
    workdir = EXPERIMENT_ROOT / "_runs" / task_id
    workdir.mkdir(parents=True, exist_ok=True)
    script = workdir / "generated_program.py"
    script.write_text(code, encoding="utf-8")
    call_log = workdir / "skill_calls.jsonl"
    if call_log.exists():
        call_log.unlink()
    environment = execution_environment(allow_skill_client, call_log)

    started = time.perf_counter()
    try:
        completed = subprocess.run(
            [PYTHON_EXE, str(script)],
            cwd=str(workdir),
            env=environment,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        return {
            "returncode": completed.returncode,
            "stdout": completed.stdout[-20000:],
            "stderr": completed.stderr[-4000:],
            "duration_s": round(time.perf_counter() - started, 3),
            "timeout": False,
            "workdir": str(workdir),
            "environment_mode": "whitelist",
            "isolation": "best_effort_process_isolation",
            **_call_log_result(call_log),
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "returncode": -1,
            "stdout": (exc.stdout or "")[-20000:] if isinstance(exc.stdout, str) else "",
            "stderr": f"timeout after {timeout}s",
            "duration_s": round(time.perf_counter() - started, 3),
            "timeout": True,
            "workdir": str(workdir),
            "environment_mode": "whitelist",
            "isolation": "best_effort_process_isolation",
            **_call_log_result(call_log),
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "returncode": -2,
            "stdout": "",
            "stderr": f"{type(exc).__name__}: {exc}",
            "duration_s": round(time.perf_counter() - started, 3),
            "timeout": False,
            "workdir": str(workdir),
            "environment_mode": "whitelist",
            "isolation": "best_effort_process_isolation",
            **_call_log_result(call_log),
        }


def _read_call_log(path: Path) -> list[dict]:
    """读取 skill_client 记录的完整 MCP 工具调用（全部工具，不只是 execute_skill）。"""
    if not path.exists():
        return []
    calls: list[dict] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            calls.append(payload)
    return calls


def _is_execute_call(call: dict) -> bool:
    """兼容旧记录：旧格式只有 execute_skill 且无 tool_name 字段。"""
    if call.get("tool_name"):
        return call["tool_name"] == "execute_skill"
    return bool(call.get("skill_id"))
