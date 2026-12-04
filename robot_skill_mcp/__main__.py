"""Launch with python -m robot_skill_mcp [--config PATH]."""
import argparse
from configparser import ConfigParser
from functools import wraps
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from core import SkillNotFoundError, ValidationError
from .service import SkillService


def public_tool(method):
    @wraps(method)
    def call(*args, **kwargs):
        # Do not redirect the global sys.stdout here: MCP stdio transport owns
        # stdout, and mutating it concurrently would corrupt protocol frames.
        # Service code does not print to stdout; diagnostics go to stderr via logging.
        try:
            return method(*args, **kwargs)
        except SkillNotFoundError:
            code, message = "skill_not_found", "Unknown skill_id"
        except LookupError as exc:
            code, message = "not_found", str(exc)
        except (ValueError, ValidationError) as exc:
            code, message = "validation_error", str(exc)
        except Exception:
            code, message = "internal_error", "Tool call failed"
        return {"status": "error", "error": {"code": code, "message": message}}
    return call


def build_server(service):
    server = FastMCP("Robot Skill Library", log_level="WARNING", instructions=(
        "Discover skill contracts via get_skill_metadata (agent_contract) before calling. "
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
