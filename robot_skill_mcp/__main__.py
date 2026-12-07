"""Launch with python -m robot_skill_mcp [--config PATH]."""
import argparse
from configparser import ConfigParser
from functools import wraps
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from core import SkillNotFoundError, ValidationError
from core.exceptions import SkillLibraryError, error_code_for, is_recoverable
from .service import SkillService


def _tool_error(exc: BaseException, legacy_code: str) -> dict:
    """把工具级异常转换为统一结构化错误对象。"""
    details = dict(getattr(exc, "details", {}) or {})
    skill_id = details.get("skill_id") or ""
    return {
        "status": "error",
        "error": {
            "error_code": error_code_for(exc) if isinstance(exc, SkillLibraryError) else "INTERNAL_ERROR",
            "message": str(exc) or "Tool call failed",
            "details": details,
            "skill_id": str(skill_id),
            "recoverable": is_recoverable(exc),
            "code": legacy_code,
        },
    }


def public_tool(method):
    @wraps(method)
    def call(*args, **kwargs):
        # Do not redirect the global sys.stdout here: MCP stdio transport owns
        # stdout, and mutating it concurrently would corrupt protocol frames.
        # Service code does not print to stdout; diagnostics go to stderr via logging.
        try:
            return method(*args, **kwargs)
        except SkillNotFoundError as exc:
            return _tool_error(exc, "skill_not_found")
        except LookupError as exc:
            return _tool_error(exc, "not_found")
        except (ValueError, ValidationError) as exc:
            return _tool_error(exc, "validation_error")
        except Exception as exc:  # noqa: BLE001
            return _tool_error(exc, "internal_error")
    return call


def build_server(service):
    server = FastMCP("Robot Skill Library", log_level="WARNING", instructions=(
        "Discover skills via search_skills/list_skills, then call get_skill_metadata before executing. "
        "METADATA READ POLICY: prefer get_skill_metadata(mode='compact') first; it gives the short "
        "function, input/output summary, scope and required calling constraints. Read "
        "get_skill_metadata(mode='full') only when compact information is insufficient (you need the "
        "math formula, algorithm notes, full parameter contract or examples). Do not repeatedly read "
        "the full description of a skill you already fetched in this context; reuse the information "
        "you already have. "
        "Create a context and reuse it for related calls. "
        "PROVENANCE RULE: result.provenance is the authoritative record of execution origin "
        "(execution_source, observation_source, adapter_source, validation_environment, execution_mode). "
        "result.source is a legacy compatibility field only; pure computation may report source=mock. "
        "Never infer that a real robot or mock execution occurred from result.source alone. "
        "In offline mode the default model is an offline computation model, NOT a connected robot; "
        "robot execution requires an explicitly injected backend in mock mode."
    ))
    for method in (service.list_skills, service.search_skills, service.get_skill_metadata,
                   service.create_context, service.close_context, service.execute_skill,
                   service.get_robot_state, service.get_world_state, service.get_execution_trace):
        server.add_tool(public_tool(method), structured_output=True)
    return server


def main():
    parser = argparse.ArgumentParser(description="Robot Skill Library MCP server (stdio)")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("server.ini"))
    args = parser.parse_args()
    config = ConfigParser()
    if not config.read(args.config, encoding="utf-8") or config.get("server", "execution_mode", fallback="") != "offline":
        parser.error("A [server] configuration with execution_mode = offline is required")
    build_server(SkillService(execution_mode="offline")).run(transport="stdio")


if __name__ == "__main__":
    main()
