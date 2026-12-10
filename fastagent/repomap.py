import ast
import asyncio
import os
import re
import shutil
import time
from pathlib import Path
import anyio
from fastagent.config import is_sensitive_path
from fastagent.telemetry import new_request_id, record_run

SKIP_DIRS = {".git", "node_modules", ".venv", "__pycache__", "dist", "build", ".next", ".cache"}
MAX_OUTPUT_BYTES = 35000

JS_TS_RE = re.compile(
    r"^\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?(?:function\s+([A-Za-z0-9_$]+)|class\s+([A-Za-z0-9_$]+)|interface\s+([A-Za-z0-9_$]+)|type\s+([A-Za-z0-9_$]+)\s*=|const\s+([A-Za-z0-9_$]+)\s*=\s*(?:async\s*)?\([^)]*\)\s*=>)"
)
GO_RE = re.compile(r"^\s*(?:func\s+(?:\([^)]+\)\s*)?([A-Za-z0-9_]+)|type\s+([A-Za-z0-9_]+)\s+(?:struct|interface))")
RUST_RE = re.compile(r"^\s*(?:pub\s+)?(?:async\s+)?(?:fn|struct|enum|trait|impl)\s+([A-Za-z0-9_]+)")
C_JAVA_RE = re.compile(r"^\s*(?:public|private|protected|static|final|abstract|\s)*\b(?:class|interface|enum|struct)\s+([A-Za-z0-9_]+)")


def extract_symbols(path: Path, max_symbols: int = 30) -> list[str]:
    suffix = path.suffix.lower()
    if suffix not in {".py", ".js", ".ts", ".tsx", ".jsx", ".mjs", ".go", ".rs", ".java", ".c", ".cpp", ".h", ".hpp"}:
        return []
    try:
        if path.stat().st_size > 262144:
            return []
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []

    symbols: list[str] = []
    if suffix == ".py":
        try:
            tree = ast.parse(text)
        except SyntaxError:
            return []
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                symbols.append(f"class {node.name} (L{node.lineno})")
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        symbols.append(f"  def {node.name}.{sub.name} (L{sub.lineno})")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
                symbols.append(f"{prefix} {node.name} (L{node.lineno})")
            if len(symbols) >= max_symbols:
                break
        return symbols[:max_symbols]

    pattern = {
        ".js": JS_TS_RE,
        ".ts": JS_TS_RE,
        ".tsx": JS_TS_RE,
        ".jsx": JS_TS_RE,
        ".mjs": JS_TS_RE,
        ".go": GO_RE,
        ".rs": RUST_RE,
    }.get(suffix, C_JAVA_RE)

    for idx, line in enumerate(text.splitlines(), 1):
        m = pattern.match(line)
        if m:
            name = next((g for g in m.groups() if g), None)
            if name:
                symbols.append(f"{name} (L{idx})")
                if len(symbols) >= max_symbols:
                    break
    return symbols


async def _list_files(root_path: Path, config: dict) -> list[Path]:
    rg_bin = str(config.get("rg_command", "") or "").strip()
    if not (rg_bin and Path(rg_bin).exists()):
        rg_bin = shutil.which("rg") or ""
    if rg_bin:
        cmd = [rg_bin, "--files", "-g", "!.git", "-g", "!node_modules", "-g", "!.venv", "-g", "!__pycache__", "-g", "!dist", "-g", "!build"]
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(root_path),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout_b, _ = await asyncio.wait_for(proc.communicate(), timeout=15)
            if proc.returncode in (0, 1):
                rels = [line.strip() for line in stdout_b.decode("utf-8", errors="replace").splitlines() if line.strip()]
                return [root_path / r for r in sorted(rels)]
        except (OSError, asyncio.TimeoutError):
            pass

    def _walk() -> list[Path]:
        found: list[Path] = []
        for cur, dirs, files in os.walk(root_path):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
            for fn in sorted(files):
                found.append(Path(cur) / fn)
        return found

    return await anyio.to_thread.run_sync(_walk)


def _inspect_file(path: Path, root_path: Path, include_symbols: bool) -> dict:
    rel = str(path.relative_to(root_path))
    try:
        size = path.stat().st_size
    except OSError:
        size = 0
    symbols = extract_symbols(path) if include_symbols else []
    return {"path": rel, "bytes": size, "symbols": symbols}


async def repo_map(
    root: str,
    config: dict,
    max_depth: int = 3,
    max_files: int = 200,
    include_symbols: bool = True,
    record_telemetry: bool = True,
) -> dict:
    start = time.monotonic()
    request_id = new_request_id()
    try:
        root_path = Path(root).expanduser().resolve()
    except (OSError, RuntimeError, ValueError):
        return {"request_id": request_id, "error": "invalid_root", "elapsed_ms": round((time.monotonic() - start) * 1000)}
    if not root_path.is_dir():
        return {"request_id": request_id, "error": "root_not_directory", "elapsed_ms": round((time.monotonic() - start) * 1000)}
    if is_sensitive_path(root_path):
        return {"request_id": request_id, "error": "denied_sensitive_root", "elapsed_ms": round((time.monotonic() - start) * 1000)}

    all_paths = await _list_files(root_path, config)
    depth_limit = max(1, min(int(max_depth), 10))
    file_limit = max(1, min(int(max_files), 500))

    filtered: list[Path] = []
    for p in all_paths:
        if is_sensitive_path(p):
            continue
        rel_parts = p.relative_to(root_path).parts
        if len(rel_parts) <= depth_limit:
            filtered.append(p)

    truncated_count = max(0, len(filtered) - file_limit)
    selected = filtered[:file_limit]

    entries = await asyncio.gather(
        *(anyio.to_thread.run_sync(_inspect_file, p, root_path, include_symbols) for p in selected)
    )

    kept_entries: list[dict] = []
    running_bytes = 0
    byte_truncated = False
    for entry in entries:
        est = len(entry["path"]) + 32 + sum(len(s) + 4 for s in entry["symbols"])
        if running_bytes + est > MAX_OUTPUT_BYTES and kept_entries:
            byte_truncated = True
            break
        kept_entries.append(entry)
        running_bytes += est

    total_ms = round((time.monotonic() - start) * 1000)
    if record_telemetry:
        record_run(
            config,
            {
                "request_id": request_id,
                "tool": "repo_map",
                "route": "local",
                "mode": "raw",
                "status": "ok",
                "total_ms": total_ms,
                "local_io_ms": total_ms,
                "files_requested": len(filtered),
                "files_read": len(kept_entries),
            },
            {
                "root": str(root_path),
                "total_matching_files": len(filtered),
                "returned_files": len(kept_entries),
                "truncated": truncated_count > 0 or byte_truncated,
                "files_resolved": [str(root_path / e["path"]) for e in kept_entries[:100]],
                "repo_files": kept_entries[:100],
            },
        )
    return {
        "request_id": request_id,
        "root": str(root_path),
        "total_matching_files": len(filtered),
        "returned_files": len(kept_entries),
        "truncated": truncated_count > 0 or byte_truncated,
        "files": kept_entries,
        "elapsed_ms": total_ms,
    }
