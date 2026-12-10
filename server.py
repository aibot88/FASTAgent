import os
from pathlib import Path
from typing import Any
from mcp.server.fastmcp import FastMCP
from fastagent.compare import run_neon_compare
from fastagent.config import ROOT, load_config
from fastagent.reader import batch_read as run_batch_read
from fastagent.repomap import repo_map as run_repo_map
from fastagent.search import batch_grep as run_batch_grep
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
def open_monitor(limit: int = 50) -> dict[str, Any]:
    """Open the FASTAgent Monitor dashboard showing live runs, timings, reasoning chains, and Neon A/B comparisons."""
    return list_runs(config, limit=limit)


@mcp.tool(meta=APP_ONLY_META)
def app_list_runs(limit: int = 50, tool_filter: str = "", status_filter: str = "") -> dict[str, Any]:
    """Internal app-only tool to list FASTAgent runs and KPIs."""
    return list_runs(config, limit=limit, tool_filter=tool_filter, status_filter=status_filter)


@mcp.tool(meta=APP_ONLY_META)
def app_get_trace(request_id: str) -> dict[str, Any]:
    """Internal app-only tool to fetch full trace, reasoning chains, and saved comparisons."""
    return get_trace(config, request_id)


@mcp.tool(meta=APP_ONLY_META)
def app_save_feedback(request_id: str, label: str, note: str = "") -> dict[str, Any]:
    """Internal app-only tool to save attribution feedback on a run."""
    return save_feedback(config, request_id, label, note)


@mcp.tool(meta=APP_ONLY_META)
async def app_run_neon_compare(request_id: str, baseline_model: str = "gemini-4-neon-xhigh") -> dict[str, Any]:
    """Internal app-only tool to run an official agy Gemini Neon baseline comparison."""
    return await run_neon_compare(request_id=request_id, config=config, baseline_model=baseline_model)


@mcp.tool()
async def batch_read(
    files: list[str | dict[str, Any]],
    query: str = "",
    max_raw_bytes: int = 0,
    force_mode: str = "auto",
) -> dict[str, Any]:
    """Read multiple local files or line ranges (e.g. 'a.py:1-80') in one call. Strictly read-only.

    When total bytes <= max_raw_bytes (default 40KB), returns verbatim line-numbered text immediately.
    When total bytes > max_raw_bytes and query is non-empty, fans out parallel DeepSeek V4.1 Flash (max)
    Map-Reduce for high-recall breadth tasks in its sweet spot (scoped code lookup, security clue
    scanning, literature/doc triage), falling back to truncated raw text if unconfigured.
    Treat mode="reduced" as an index only; verify critical lines with force_mode="raw" before
    architecture design, security false-positive triage, data analysis, or edits.
    """
    return await run_batch_read(
        files=files,
        config=config,
        query=query,
        max_raw_bytes=max_raw_bytes,
        force_mode=force_mode,
    )


@mcp.tool()
async def batch_grep(
    root: str,
    patterns: list[str],
    glob: str = "",
    max_matches_per_pattern: int = 50,
    context_lines: int = 2,
    query: str = "",
) -> dict[str, Any]:
    """Search multiple regex/literal patterns concurrently under root using ripgrep.

    Ideal for multi-symbol tracing, call-site lookup, and high-recall security sink/pattern sweeps
    in one turn. If output exceeds max_raw_bytes and query is non-empty, reduces via parallel
    DeepSeek V4.1 Flash (max) for breadth triage, falling back to truncated raw matches if unconfigured.
    """
    return await run_batch_grep(
        root=root,
        patterns=patterns,
        config=config,
        glob=glob,
        max_matches_per_pattern=max_matches_per_pattern,
        context_lines=context_lines,
        query=query,
    )


@mcp.tool()
async def repo_map(
    root: str,
    max_depth: int = 3,
    max_files: int = 200,
    include_symbols: bool = True,
) -> dict[str, Any]:
    """Return a compact file tree and top-level AST/regex symbols for a repository in one call.

    Avoids serial directory listing turns and automatically excludes sensitive files and build/dependency folders.
    """
    return await run_repo_map(
        root=root,
        config=config,
        max_depth=max_depth,
        max_files=max_files,
        include_symbols=include_symbols,
    )


@mcp.tool()
async def fast_solve(
    task: str,
    files: list[str | dict[str, Any]] | None = None,
    context: str = "",
    skip_decision: bool = False,
) -> dict[str, Any]:
    """Delegate an independent read-only task to DeepSeek V4.1 Flash (Decision: low -> Worker: max).

    Pass local file paths or 'path:start-end' in files so FASTAgent reads them locally without
    duplicating code in the host prompt. Decision (low) routes sweet-spot tasks (scoped code/tests,
    single/few-file bug fixes, high-recall security clue scanning, literature/doc triage) to Worker (max).
    If status is local_required, continue handling the task in Gemini Neon.
    """
    return await run_fast_solve(
        task=task,
        config=config,
        files=files,
        context=context,
        skip_decision=skip_decision,
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
