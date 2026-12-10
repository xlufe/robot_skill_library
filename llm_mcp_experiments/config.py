"""LLM-MCP 实验系统配置。

所有路径与 LLM 服务均可通过环境变量覆盖，不再硬编码 Windows 绝对路径：

- ``RSL_EXPERIMENT_PROJECT_ROOT``：技能库项目根目录（默认：本文件所在目录的上级）
- ``RSL_EXPERIMENT_REPORT_ROOT``：报告输出目录（默认：项目根上两级目录下的 ``lib-Report``）
- ``RSL_EXPERIMENT_PYTHON``：启动 MCP Server 的 Python 解释器（默认：当前解释器 ``sys.executable``）
- ``RSL_EXPERIMENT_YAML_SHIM``：可选 PyYAML 兼容 shim 目录（默认：内置 ``_yaml_shim``，
  仅在真实 PyYAML 不可用时注入）
- ``RSL_EXPERIMENT_BASE_URL`` / ``RSL_EXPERIMENT_MODEL``：LLM 服务与模型
- ``RSL_EXPERIMENT_CREDENTIALS_FILE``：可选凭据文件路径（默认 ``~/.dsh/.credentials.yaml``）
- ``RSL_EXPERIMENT_CODE_TIMEOUT``：生成代码执行超时秒数（默认 180）
- ``DEEPSEEK_API_KEY``：优先使用的 API Key 环境变量

密钥只在主进程内存中使用；生成代码子进程使用白名单环境变量，永远拿不到 API Key
与凭据文件路径。
"""
from __future__ import annotations

import importlib.util
import hashlib
import os
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

# ---------------------------------------------------------------- 路径（可配置）

EXPERIMENT_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = Path(os.environ.get("RSL_EXPERIMENT_PROJECT_ROOT") or EXPERIMENT_ROOT.parent).resolve()
REPORT_ROOT = Path(
    os.environ.get("RSL_EXPERIMENT_REPORT_ROOT")
    or PROJECT_ROOT.parent.parent / "lib-Report"
).resolve()
PYTHON_EXE = os.environ.get("RSL_EXPERIMENT_PYTHON") or sys.executable
YAML_SHIM = Path(
    os.environ.get("RSL_EXPERIMENT_YAML_SHIM") or EXPERIMENT_ROOT / "_yaml_shim"
).resolve()

# ---------------------------------------------------------------- LLM 配置

BASE_URL = os.environ.get("RSL_EXPERIMENT_BASE_URL", "https://api.deepseek.com")
MODEL = os.environ.get("RSL_EXPERIMENT_MODEL", "deepseek-flash")
TEMPERATURE = float(os.environ.get("RSL_EXPERIMENT_TEMPERATURE", "0.3"))
# deepseek-flash 默认开启 reasoning，reasoning_tokens 计入 max_tokens；
# 长代码任务会在 reasoning 阶段被截断。显式关闭 thinking，保证 A/B 同构。
MAX_TOKENS = int(os.environ.get("RSL_EXPERIMENT_MAX_TOKENS", "8192"))
THINKING_CONFIG = {"type": "disabled"}
MAX_TURNS = int(os.environ.get("RSL_EXPERIMENT_MAX_TURNS", "25"))
REQUEST_TIMEOUT = float(os.environ.get("RSL_EXPERIMENT_REQUEST_TIMEOUT", "180"))
CODE_TIMEOUT_S = float(os.environ.get("RSL_EXPERIMENT_CODE_TIMEOUT", "180"))
# 网络瞬断重试：APIConnectionError 等可重试错误最多尝试次数
LLM_RETRIES = int(os.environ.get("RSL_EXPERIMENT_LLM_RETRIES", "3"))

# 重复次数（AB 对照实验要求每任务至少 3 次）
REPEATS = int(os.environ.get("RSL_EXPERIMENT_REPEATS", "3"))

# 实验范围：只使用已审计并测试通过的 Common L1 技能
ALLOWED_SKILL_PREFIXES = ("common.",)


# ---------------------------------------------------------------- 依赖与 shim

def _is_shim_origin(origin: str | None) -> bool:
    return "_yaml_shim" in (origin or "").replace("\\", "/")


def _path_without_shim() -> list[str]:
    """当前 ``sys.path`` 去掉内置 shim 后的搜索路径。"""
    result: list[str] = []
    shim = YAML_SHIM.resolve()
    for entry in sys.path:
        try:
            if Path(entry or os.getcwd()).resolve() == shim:
                continue
        except (OSError, RuntimeError):
            pass
        result.append(entry)
    return result


def real_yaml_available() -> bool:
    """主进程解释器是否真的有 PyYAML（不把内置 shim 当成已安装依赖）。"""
    import importlib.machinery

    try:
        spec = importlib.machinery.PathFinder.find_spec("yaml", _path_without_shim())
    except (ImportError, ValueError):
        return False
    return spec is not None and not _is_shim_origin(spec.origin)


def yaml_shim_path() -> Path | None:
    """返回需要注入的 YAML shim 目录；真实 PyYAML 可用时返回 None。"""
    if real_yaml_available():
        return None
    candidate = YAML_SHIM / "yaml" / "__init__.py"
    return YAML_SHIM if candidate.exists() else None


def child_pythonpath(*, include_project: bool, include_shim: bool = True) -> list[str]:
    """构造子进程 PYTHONPATH 条目（不含生成代码不需要的路径）。"""
    entries: list[str] = []
    if include_shim:
        shim = yaml_shim_path()
        if shim is not None:
            entries.append(str(shim))
    if include_project:
        entries.append(str(PROJECT_ROOT))
    return entries


def base_child_environment() -> dict[str, str]:
    """子进程基础环境白名单：不含 API Key、凭据路径、用户目录。"""
    allowed = (
        "PATH", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "TEMP", "TMP",
        "COMSPEC", "PATHEXT", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE",
        "LANG", "LC_ALL",
    )
    environment = {key: os.environ[key] for key in allowed if key in os.environ}
    environment["PYTHONIOENCODING"] = "utf-8"
    environment["PYTHONUNBUFFERED"] = "1"
    return environment


def mcp_server_environment() -> dict[str, str]:
    """MCP Server 子进程环境：白名单 + 项目路径；不携带任何 API Key。"""
    environment = base_child_environment()
    environment["PYTHONPATH"] = os.pathsep.join(
        child_pythonpath(include_project=True))
    return environment


def execution_environment(allow_skill_client: bool, call_log: Path | None = None) -> dict[str, str]:
    """生成代码子进程环境。

    - A 组：仅系统白名单（无 PYTHONPATH、无 RSL_* 配置、无项目路径、无凭据）。
    - B 组：只注入 SkillClient 必需配置（实验目录 + RSL_PROJECT_ROOT/RSL_PYTHON/
      RSL_CALL_LOG，必要时 YAML shim）；不注入项目根到生成代码的 sys.path。
    """
    environment = base_child_environment()
    if not allow_skill_client:
        return environment
    # 只把实验目录（skill_client 所在）与可选 shim 加入 PYTHONPATH；
    # 项目根不进入生成代码的 sys.path，生成代码只能通过 MCP 调用技能。
    entries = [str(EXPERIMENT_ROOT)]
    shim = yaml_shim_path()
    if shim is not None:
        entries.append(str(shim))
    environment["PYTHONPATH"] = os.pathsep.join(entries)
    environment["RSL_PROJECT_ROOT"] = str(PROJECT_ROOT)
    environment["RSL_PYTHON"] = PYTHON_EXE
    if call_log is not None:
        environment["RSL_CALL_LOG"] = str(call_log)
    if shim is not None:
        environment["RSL_YAML_SHIM"] = str(shim)
    return environment


# ---------------------------------------------------------------- 密钥

def load_api_key() -> str:
    """读取 DeepSeek API Key（环境变量或独立凭据文件），仅返回内存字符串。"""
    env_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if env_key:
        return env_key
    credentials = Path(
        os.environ.get("RSL_EXPERIMENT_CREDENTIALS_FILE")
        or Path.home() / ".dsh" / ".credentials.yaml"
    )
    if not credentials.exists():
        raise RuntimeError(
            "未找到 DEEPSEEK_API_KEY（环境变量），且凭据文件不存在；"
            "请设置 DEEPSEEK_API_KEY 或 RSL_EXPERIMENT_CREDENTIALS_FILE")
    text = credentials.read_text(encoding="utf-8")
    match = re.search(r"^\s*DEEPSEEK_API_KEY:\s*(\S+)\s*$", text, re.MULTILINE)
    if not match:
        raise RuntimeError("凭据文件中未找到 DEEPSEEK_API_KEY")
    return match.group(1)


def llm_config() -> dict:
    """返回可记录的 LLM 配置（不含密钥）。"""
    return {
        "provider": "deepseek",
        "base_url": BASE_URL,
        "model": MODEL,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "max_turns": MAX_TURNS,
        "request_timeout_s": REQUEST_TIMEOUT,
        "thinking": THINKING_CONFIG,
    }


# ---------------------------------------------------------------- 源码版本

_SOURCE_HASH_EXCLUDE_DIRS = {
    "__pycache__", ".git", ".pytest_cache", "_runs", "node_modules", ".mypy_cache",
}
_SOURCE_HASH_SUFFIXES = {
    ".py", ".md", ".txt", ".yaml", ".yml", ".toml", ".cfg", ".ini", ".json",
}
_SOURCE_HASH_SKIP_NAMES = {"skill_calls.jsonl"}


def _git(args: list[str]) -> tuple[int, str]:
    try:
        completed = subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), *args],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
        )
        output = completed.stdout.strip() if completed.returncode == 0 else completed.stderr.strip()
        return completed.returncode, output
    except (OSError, subprocess.SubprocessError) as exc:  # noqa: BLE001
        return -1, f"{type(exc).__name__}: {exc}"


@lru_cache(maxsize=1)
def source_version() -> dict:
    """记录源码版本：git commit、工作区是否有未提交修改、源码树哈希。

    非 git 仓库或 git 不可用时对应字段为 ``None`` 并给出 ``git_error``，
    不伪造版本信息。源码树哈希覆盖项目内源码/配置/文档文件（排除缓存与
    实验运行产物），用于把实验报告对应到实际源码状态。
    """
    code, commit = _git(["rev-parse", "HEAD"])
    if code == 0:
        git_commit: str | None = commit
        dirty_code, dirty = _git(["status", "--porcelain"])
        git_worktree_dirty: bool | None = bool(dirty) if dirty_code == 0 else None
        git_error = ""
    else:
        git_commit = None
        git_worktree_dirty = None
        git_error = commit

    digest = hashlib.sha256()
    file_count = 0
    for path in sorted(PROJECT_ROOT.rglob("*")):
        if not path.is_file() or path.name in _SOURCE_HASH_SKIP_NAMES:
            continue
        relative_parts = path.relative_to(PROJECT_ROOT).parts
        if any(part in _SOURCE_HASH_EXCLUDE_DIRS for part in relative_parts):
            continue
        if path.suffix.lower() not in _SOURCE_HASH_SUFFIXES:
            continue
        relative = path.relative_to(PROJECT_ROOT).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).hexdigest().encode("ascii"))
        digest.update(b"\n")
        file_count += 1
    return {
        "git_commit": git_commit,
        "git_worktree_dirty": git_worktree_dirty,
        "source_tree_hash": digest.hexdigest(),
        "source_tree_file_count": file_count,
        "source_tree_hash_algorithm": "sha256(relpath\\0sha256(content))",
        "project_root": str(PROJECT_ROOT),
        "git_error": git_error,
    }


def environment_config() -> dict:
    """记录实验环境配置（路径与依赖），供报告复现。"""
    return {
        "project_root": str(PROJECT_ROOT),
        "experiment_root": str(EXPERIMENT_ROOT),
        "report_root": str(REPORT_ROOT),
        "python_exe": PYTHON_EXE,
        "yaml_shim": str(yaml_shim_path()) if yaml_shim_path() else None,
        "real_pyyaml": real_yaml_available(),
        "code_timeout_s": CODE_TIMEOUT_S,
        "repeats": REPEATS,
        "source_version": source_version(),
    }


def redact(text: str) -> str:
    """兜底脱敏：把 sk- 开头的高熵串替换掉，避免任何密钥进入记录。"""
    return re.sub(r"sk-[A-Za-z0-9_\-]{8,}", "sk-***REDACTED***", text or "")
