import ast
import tomllib
from pathlib import Path

from mcphub import DEFAULT_SERVERS

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_electrical_server_is_registered_for_agent_runners() -> None:
    runner_file = REPO_ROOT / "src/agent/runner.py"
    module = ast.parse(runner_file.read_text(encoding="utf-8"))
    assignment = next(
        node
        for node in module.body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "DEFAULT_SERVER_PATHS"
    )
    server_paths = ast.literal_eval(assignment.value)

    assert server_paths["electrical"] == "electrical-mcp-server"


def test_electrical_server_is_registered_for_mcphub_clients() -> None:
    assert DEFAULT_SERVERS["electrical"] == ["uv", "run", "electrical-mcp-server"]


def test_electrical_server_entry_point_is_installed() -> None:
    pyproject = tomllib.loads(
        (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )

    assert pyproject["project"]["scripts"]["electrical-mcp-server"] == (
        "servers.electrical.main:main"
    )
