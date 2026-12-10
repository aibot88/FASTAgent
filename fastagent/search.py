import asyncio
import re
import shutil
import time
from pathlib import Path
from fastagent.config import is_sensitive_path
from fastagent.reducer import reduce_items
from fastagent.telemetry import new_request_id, record_run

DEFAULT_EXCLUDES = [
    "!.git",
    "!node_modules",
    "!.venv",
    "!__pycache__",
    "!.env",
    "!.env.*",
    "!*.pem",
    "!*.key",
    "!*.p12",
    "!*.pfx",
]

NOISY_EXCLUDES = [
    "!package-lock.json",
    "!yarn.lock",
    "!pnpm-lock.yaml",
    "!Cargo.lock",
    "!uv.lock",
    "!poetry.lock",
    "!*.min.js",
    "!*.min.css",
    "!*.min.mjs",
    "!*.min.cjs",
    "!*.map",
]


_MATCH_LINE_RE = re.compile(r"^(.+?):(\d+):")


def _resolve_rg(config: dict) -> str | None:
    configured = str(config.get("rg_command", "") or "").strip()
    if configured and Path(configured).exists():
        return configured
    return shutil.which("rg")


def _extract_matched_files(results: list[dict], root: Path, limit: int = 100) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for r in results:
        for line in r.get("output", "").splitlines():
            if line == "--":
                continue
            m = _MATCH_LINE_RE.match(line)
            if not m:
                continue
            resolved = (root / m.group(1)).resolve()
            if is_sensitive_path(resolved):
                continue
            s = str(resolved)
            if s not in seen:
                seen.add(s)
                out.append(s)
                if len(out) >= limit:
                    return out
    return out


def _summarize_matches_for_trace(
    results: list[dict],
    max_chars_per_pattern: int = 4000,
    max_total_chars: int = 16000,
) -> list[dict]:
    out: list[dict] = []
    remaining = max_total_chars
    for r in results:
        text = r.get("output", "")
        match_lines = sum(1 for line in text.splitlines() if _MATCH_LINE_RE.match(line))
        cap = min(max_chars_per_pattern, max(0, remaining))
        if cap == 0:
            preview = "... [trace preview truncated]" if text else ""
        elif len(text) > cap:
            preview = text[:cap] + "\n... [trace preview truncated]"
        else:
            preview = text
        remaining = max(0, remaining - len(preview))
        out.append(
            {
                "pattern": r["pattern"],
                "status": r["status"],
                "bytes": r["bytes"],
                "match_lines": match_lines,
                "preview": preview,
            }
        )
    return out


def _filter_sensitive_lines(text: str, root: Path) -> str:
    kept: list[str] = []
    for line in text.splitlines():
        if line == "--":
            kept.append(line)
            continue
        sep = line.find(":")
        if sep > 0:
            rel = line[:sep]
            if not is_sensitive_path(root / rel):
                kept.append(line)
        else:
            kept.append(line)
    return "\n".join(kept)


async def batch_grep(
    root: str,
    patterns: list[str],
    config: dict,
    glob: str = "",
    max_matches_per_pattern: int = 50,
    context_lines: int = 2,
    query: str = "",
    record_telemetry: bool = True,
) -> dict:
    start = time.monotonic()
    request_id = new_request_id()
    try:
        root_path = Path(root).expanduser().resolve()
    except (OSError, RuntimeError, ValueError):
        return {"request_id": request_id, "mode": "error", "error": "invalid_root", "elapsed_ms": round((time.monotonic() - start) * 1000)}
    if not root_path.is_dir():
        return {"request_id": request_id, "mode": "error", "error": "root_not_directory", "elapsed_ms": round((time.monotonic() - start) * 1000)}
    if is_sensitive_path(root_path):
        return {"request_id": request_id, "mode": "error", "error": "denied_sensitive_root", "elapsed_ms": round((time.monotonic() - start) * 1000)}

    rg_bin = _resolve_rg(config)
    if not rg_bin:
        return {"request_id": request_id, "mode": "error", "error": "rg_not_found", "elapsed_ms": round((time.monotonic() - start) * 1000)}

    clean_patterns = [str(p) for p in patterns if str(p).strip()][:20]
    if not clean_patterns:
        return {"request_id": request_id, "mode": "raw", "root": str(root_path), "matches": [], "total_bytes": 0, "elapsed_ms": round((time.monotonic() - start) * 1000)}

    sem = asyncio.Semaphore(8)
    raw_limit = int(config.get("max_raw_bytes", 40000))
    max_count = max(1, min(int(max_matches_per_pattern), 200))
    ctx = max(0, min(int(context_lines), 10))

    async def run_pattern(pat: str) -> dict:
        cmd = [
            rg_bin,
            "--line-number",
            "--no-heading",
            "--color=never",
            "--max-count",
            str(max_count),
            "-C",
            str(ctx),
        ]
        for ex in DEFAULT_EXCLUDES:
            cmd.extend(["-g", ex])
        if glob.strip():
            cmd.extend(["-g", glob.strip()])
        else:
            for ex in NOISY_EXCLUDES:
                cmd.extend(["-g", ex])
        cmd.extend(["--", pat, "."])
        async with sem:
            try:
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    cwd=str(root_path),
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                stdout_b, _ = await asyncio.wait_for(proc.communicate(), timeout=15)
            except asyncio.TimeoutError:
                try:
                    proc.kill()
                    await proc.communicate()
                except ProcessLookupError:
                    pass
                return {"pattern": pat, "status": "timeout", "output": "", "bytes": 0}
            except OSError:
                return {"pattern": pat, "status": "exec_error", "output": "", "bytes": 0}
        if proc.returncode not in (0, 1):
            return {"pattern": pat, "status": f"rg_exit_{proc.returncode}", "output": "", "bytes": 0}
        text = stdout_b.decode("utf-8", errors="replace")
        filtered = _filter_sensitive_lines(text, root_path)
        return {
            "pattern": pat,
            "status": "ok",
            "output": filtered,
            "bytes": len(filtered.encode("utf-8")),
        }

    io_t0 = time.monotonic()
    results = await asyncio.gather(*(run_pattern(p) for p in clean_patterns))
    local_io_ms = round((time.monotonic() - io_t0) * 1000)
    total_bytes = sum(r["bytes"] for r in results)
    matched_files = _extract_matched_files(results, root_path)

    if total_bytes > raw_limit and query.strip():
        items = [
            {"path": f"grep:{r['pattern']}", "content": r["output"]}
            for r in results
            if r["status"] == "ok" and r["output"]
        ]
        if items:
            reduced, reducer_status = await reduce_items(items, query.strip(), config)
            if reduced is not None:
                total_ms = round((time.monotonic() - start) * 1000)
                timings = reduced.get("timings") or {}
                usage = reduced["usage"]
                resp = {
                    "request_id": request_id,
                    "mode": "reduced",
                    "model": reduced.get("model", ""),
                    "worker_effort": reduced.get("effort", ""),
                    "root": str(root_path),
                    "query": query.strip(),
                    "total_raw_bytes": total_bytes,
                    "findings": reduced["findings"],
                    "reducer_usage": usage,
                    "elapsed_ms": total_ms,
                }
                if record_telemetry:
                    record_run(
                        config,
                        {
                            "request_id": request_id,
                            "tool": "batch_grep",
                            "route": "deepseek",
                            "mode": "reduced",
                            "status": "ok",
                            "model": reduced.get("model", ""),
                            "worker_effort": reduced.get("effort", ""),
                            "total_ms": total_ms,
                            "local_io_ms": local_io_ms,
                            "worker_ms": timings.get("elapsed_ms"),
                            "worker_ttfb_ms": timings.get("ttfb_ms"),
                            "tok_per_s": timings.get("tok_per_s", 0.0),
                            "total_input_bytes": total_bytes,
                            "files_read": len(matched_files),
                            "reasoning_tokens": usage.get("reasoning_tokens", 0),
                            "completion_tokens": usage.get("completion_tokens", 0),
                            "prompt_tokens": usage.get("prompt_tokens", 0),
                            "worker_usage": usage,
                        },
                        {
                            "query": query.strip(),
                            "root": str(root_path),
                            "glob": glob.strip(),
                            "patterns": clean_patterns,
                            "files_resolved": matched_files,
                            "findings": reduced["findings"],
                            "chunk_reasoning": reduced.get("chunk_reasoning", []),
                            "timings": timings,
                        },
                    )
                return resp
            extra_status = reducer_status
        else:
            extra_status = None
    else:
        extra_status = None

    truncated = False
    if total_bytes > raw_limit and results:
        per_pat = max(400, raw_limit // len(results))
        for r in results:
            enc = r["output"].encode("utf-8")
            if len(enc) > per_pat:
                clipped = enc[:per_pat].decode("utf-8", errors="ignore")
                r["output"] = clipped + "\n... [truncated]"
                r["bytes"] = len(r["output"].encode("utf-8"))
                truncated = True

    total_ms = round((time.monotonic() - start) * 1000)
    mode = "raw_truncated" if truncated else "raw"
    resp = {
        "request_id": request_id,
        "mode": mode,
        "root": str(root_path),
        "total_bytes": total_bytes,
        "truncated": truncated,
        "matches": results,
        "elapsed_ms": total_ms,
    }
    if extra_status:
        resp["reducer_status"] = extra_status
    if record_telemetry:
        record_run(
            config,
            {
                "request_id": request_id,
                "tool": "batch_grep",
                "route": "local",
                "mode": mode,
                "status": "ok",
                "total_ms": total_ms,
                "local_io_ms": local_io_ms,
                "total_input_bytes": total_bytes,
                "files_read": len(matched_files),
            },
            {
                "query": query.strip(),
                "root": str(root_path),
                "glob": glob.strip(),
                "patterns": clean_patterns,
                "files_resolved": matched_files,
                "matches": _summarize_matches_for_trace(results),
            },
        )
    return resp
