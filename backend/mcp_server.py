"""Expose the exact same read-only investigation tools over MCP stdio.

Run from the repository root: python -m backend.mcp_server
"""

from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

from .app.model import VehicleIDS
from .app.repository import AlertRepository
from .app.tools import ToolError, ToolService


ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
ids = VehicleIDS(ROOT)
service = ToolService(AlertRepository(ROOT, ids), ids)
mcp = FastMCP("v2v-sentinel")


def run_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    try:
        return service.execute(name, arguments)
    except ToolError as exc:
        raise ValueError(str(exc)) from exc


@mcp.tool()
def inspect_alert(alert_id: str) -> dict[str, Any]:
    """Read complete telemetry for a V2V alert; its hidden dataset label is not exposed."""
    return run_tool("inspect_alert", {"alert_id": alert_id})


@mcp.tool()
def classify_alert(alert_id: str) -> dict[str, Any]:
    """Classify an alert with the original V2V Random Forest and saved StandardScaler."""
    return run_tool("classify_alert", {"alert_id": alert_id})


@mcp.tool()
def search_similar_events(alert_id: str, limit: int = 5, same_weather: bool = True) -> dict[str, Any]:
    """Find nearest labelled dataset events in the original scaled feature space."""
    return run_tool("search_similar_events", {"alert_id": alert_id, "limit": limit, "same_weather": same_weather})


if __name__ == "__main__":
    mcp.run(transport="stdio")
