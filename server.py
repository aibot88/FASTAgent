import os
from pathlib import Path
from typing import Any
from mcp.server.fastmcp import FastMCP
from fastagent.compare import (
    cancel_neon_compare,
    get_active_compare_for_request,
    get_compare_job,
    run_neon_compare,
    start_neon_compare,
)
from fastagent.config import ROOT, load_config
from fastagent.solver import fast_solve as run_fast_solve
from fastagent.telemetry import get_trace, list_runs, save_feedback

APP_URI = "ui://fastagent/monitor.html"
PANE_META = {
    "ui": {"resourceUri": APP_URI},
    "com.google.antigravity/ui": {
        "entrypoints": [
            {"type": "aux_pane", "title": "FASTAgent Monitor"},
            {"type": "global", "title": "FASTAgent Monitor"},
        ]
    },
}
APP_ONLY_META = {"ui": {"visibility": ["app"]}}

config = load_config()
mcp = FastMCP("FASTAgent")


@mcp.resource(
    APP_URI,
    name="FASTAgent Monitor",
    mime_type="text/html;profile=mcp-app",
    meta={"ui": {"prefersBorder": False}},
)
def monitor_html() -> str:
    override = os.environ.get("FASTAGENT_APP_HTML", "").strip()
    path = Path(override).expanduser() if override else (ROOT / "ui" / "dist" / "monitor.html")
    if not path.exists():
        return "<!doctype html><html><body><h3>FASTAgent Monitor UI bundle missing.</h3></body></html>"
    return path.read_text(encoding="utf-8")


@mcp.tool(name="open_monitor", title="FASTAgent Monitor", meta=PANE_META)
def open_monitor(limit: int = 50, deepseek_only: bool = True) -> dict[str, Any]:
    """Open the FASTAgent Monitor dashboard showing DeepSeek Agent runs, trajectories, diffs, reasoning chains, and Neon A/B comparisons."""
    return list_runs(config, limit=limit, deepseek_only=deepseek_only)


@mcp.tool(meta=APP_ONLY_META)
def app_list_runs(
    limit: int = 50,
    tool_filter: str = "",
    status_filter: str = "",
    llm_only: bool = False,
    stage_filter: str = "",
    deepseek_only: bool = True,
) -> dict[str, Any]:
    """Internal app-only tool to list FASTAgent runs and KPIs."""
    return list_runs(
        config,
        limit=limit,
        tool_filter=tool_filter,
        status_filter=status_filter,
        llm_only=llm_only,
        stage_filter=stage_filter,
        deepseek_only=deepseek_only,
    )


@mcp.tool(meta=APP_ONLY_META)
def app_get_trace(request_id: str) -> dict[str, Any]:
    """Internal app-only tool to fetch full trace, agent trajectory, diffs, reasoning chains, and saved comparisons."""
    doc = get_trace(config, request_id)
    if not doc.get("error"):
        doc["active_compare"] = get_active_compare_for_request(request_id)
    return doc


@mcp.tool(meta=APP_ONLY_META)
def app_save_feedback(request_id: str, label: str, note: str = "") -> dict[str, Any]:
    """Internal app-only tool to save attribution feedback on a run."""
    return save_feedback(config, request_id, label, note)


@mcp.tool(meta=APP_ONLY_META)
def app_start_neon_compare(request_id: str, baseline_model: str = "gemini-4-neon-xhigh") -> dict[str, Any]:
    """Internal app-only tool to start an async official agy Gemini Neon baseline comparison."""
    return start_neon_compare(request_id=request_id, config=config, baseline_model=baseline_model)


@mcp.tool(meta=APP_ONLY_META)
def app_get_compare_status(cmp_id: str) -> dict[str, Any]:
    """Internal app-only tool to poll an async Neon baseline comparison job."""
    return get_compare_job(cmp_id=cmp_id)


@mcp.tool(meta=APP_ONLY_META)
async def app_cancel_neon_compare(cmp_id: str) -> dict[str, Any]:
    """Internal app-only tool to cancel a running Neon baseline comparison job."""
    return await cancel_neon_compare(cmp_id=cmp_id)


@mcp.tool(meta=APP_ONLY_META)
async def app_run_neon_compare(request_id: str, baseline_model: str = "gemini-4-neon-xhigh") -> dict[str, Any]:
    """Internal app-only tool to run an official agy Gemini Neon baseline comparison."""
    return await run_neon_compare(request_id=request_id, config=config, baseline_model=baseline_model)


@mcp.tool()
async def fast_solve(
    task: str,
    cwd: str = "",
    files: list[str | dict[str, Any]] | None = None,
    context: str = "",
    allow_write: bool = True,
    skip_decision: bool = False,
) -> dict[str, Any]:
    """Delegate a scoped engineering, research, or file task to the FASTAgent sub-agent (DeepSeek V4.1 Flash).

    Uses 3-layer gating:
    - Layer 0 local rule filter rejects non-sweet-spot requests in 0ms without calling any LLM.
    - Layer 1 Decision (low) routes sweet-spot tasks to Worker (max) or returns status="local_required".
    - Layer 2 Worker (max) runs a multi-turn tool-calling loop with internal workspace-scoped
      repo_map, batch_grep, batch_read, edit_file, and write_file (no terminal/shell execution).

    Pass cwd (workspace root) and/or files. If status=="local_required", handle directly in Gemini Neon.
    """
    return await run_fast_solve(
        task=task,
        config=config,
        cwd=cwd,
        files=files,
        context=context,
        allow_write=allow_write,
        skip_decision=skip_decision,
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
