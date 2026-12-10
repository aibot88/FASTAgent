import asyncio
import json
import os
import shutil
import signal
import time
from datetime import datetime, timezone
from pathlib import Path
import anyio
from fastagent.reader import parse_file_spec, read_one
from fastagent.telemetry import get_trace, save_comparison

ALLOWED_BASELINE_MODELS = {
    "gemini-4-neon-xhigh",
    "gemini-4-neon-high",
    "gemini-4-neon-medium",
    "gemini-4-neon-low",
    "gemini-4-carbon-high",
    "gemini-4-hydrogen-high",
}


def _resolve_agy(config: dict) -> str | None:
    configured = str(config.get("agy_command", "") or "").strip()
    if configured and Path(configured).exists():
        return configured
    return shutil.which("agy")


async def run_neon_compare(
    request_id: str,
    config: dict,
    baseline_model: str = "gemini-4-neon-xhigh",
) -> dict:
    model_id = str(baseline_model or "gemini-4-neon-xhigh").strip()
    if model_id not in ALLOWED_BASELINE_MODELS:
        return {"error": "unsupported_baseline_model", "baseline_model": model_id}

    trace = get_trace(config, request_id)
    if trace.get("error"):
        return trace

    task_text = str(trace.get("task") or trace.get("query") or "").strip()
    if not task_text:
        return {"error": "no_comparable_task", "request_id": request_id}

    agy_bin = _resolve_agy(config)
    if not agy_bin:
        return {"error": "agy_cli_not_found", "request_id": request_id}

    max_file_bytes = int(config.get("max_file_bytes", 524288))
    max_batch_bytes = int(config.get("max_batch_bytes", 2097152))
    files_before = trace.get("files_before") or {}
    file_specs = list(trace.get("file_specs") or [])[:50]
    if not file_specs:
        seen_paths: set[str] = set()
        merged_paths: list[str] = []
        for p in list(trace.get("files_resolved") or []) + list(files_before.keys()):
            ps = str(p)
            if ps and ps not in seen_paths:
                seen_paths.add(ps)
                merged_paths.append(ps)
        file_specs = merged_paths[:20]

    ok_items: list[dict] = []
    used_pre_edit_snapshot = False
    newly_created_files: list[str] = []
    running = 0
    disk_specs: list[str | dict] = []
    for spec in file_specs:
        raw_p, start_line, end_line = parse_file_spec(spec)
        try:
            resolved_key = str(Path(raw_p).expanduser().resolve())
        except (OSError, RuntimeError, ValueError):
            resolved_key = raw_p
        if resolved_key in files_before and isinstance(files_before[resolved_key], dict):
            used_pre_edit_snapshot = True
            snap = files_before[resolved_key]
            if snap.get("existed", True):
                raw_text = str(snap.get("content") or "")
                all_lines = raw_text.splitlines()
                total_lines = len(all_lines)
                if start_line is not None or end_line is not None:
                    s = max(1, start_line or 1)
                    e = min(total_lines, end_line or total_lines)
                    selected = [] if s > total_lines else [(i, all_lines[i - 1]) for i in range(s, e + 1)]
                else:
                    selected = [(i, line) for i, line in enumerate(all_lines, 1)]
                formatted = "\n".join(f"L{n}: {line}" for n, line in selected)
                b_len = len(formatted.encode("utf-8"))
                if running + b_len <= max_batch_bytes or not ok_items:
                    ok_items.append(
                        {
                            "path": resolved_key,
                            "status": "ok",
                            "total_lines": total_lines,
                            "returned_lines": len(selected),
                            "bytes": b_len,
                            "truncated": bool(snap.get("truncated")),
                            "content": formatted,
                        }
                    )
                    running += b_len
            else:
                newly_created_files.append(str(snap.get("rel_path") or resolved_key))
        else:
            disk_specs.append(spec)

    if disk_specs:
        read_results = await asyncio.gather(
            *(anyio.to_thread.run_sync(read_one, spec, max_file_bytes) for spec in disk_specs)
        )
        for r in read_results:
            if r.get("status") == "ok" and (running + r["bytes"] <= max_batch_bytes or not ok_items):
                ok_items.append(r)
                running += r["bytes"]

    instruction = (
        "Complete the task accurately using ONLY the provided pre-edit numbered files and context. "
        "Do NOT call any tools (including FASTAgent) and do NOT modify files on disk. "
        "If code changes are needed, output the exact unified diff or replacement code and cite path:L<start>-L<end> spans."
        if used_pre_edit_snapshot
        else "Complete the task accurately using ONLY the provided numbered files and context. "
        "Do NOT call any tools (including FASTAgent) and do NOT modify files. "
        "Cite exact path:L<start>-L<end> spans where applicable."
    )
    prompt_parts = [instruction, f"Task:\n{task_text}"]
    if newly_created_files:
        prompt_parts.append(
            "Files created during the compared run (did not exist initially): " + ", ".join(newly_created_files)
        )
    cwd_text = str(trace.get("cwd") or "").strip()
    if cwd_text:
        prompt_parts.append(f"Workspace:\n{cwd_text}")
    ctx_preview = str(trace.get("context_preview") or "").strip()
    if ctx_preview:
        prompt_parts.append(f"Context:\n{ctx_preview}")
    for item in ok_items:
        prompt_parts.append(f"=== FILE: {item['path']} ===\n{item['content']}")
    prompt = "\n\n".join(prompt_parts)

    cmd = [
        agy_bin,
        "--model",
        model_id,
        "--output-format",
        "stream-json",
        "--disable-slash-commands",
        "--print",
        prompt,
    ]

    t0 = time.monotonic()
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=(os.name == "posix"),
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=240)
        except asyncio.TimeoutError:
            if os.name == "posix":
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                proc.kill()
            await proc.communicate()
            return {"error": "neon_timeout", "request_id": request_id, "baseline_model": model_id}
    except OSError:
        return {"error": "agy_launch_failed", "request_id": request_id, "baseline_model": model_id}

    wall_ms = round((time.monotonic() - t0) * 1000)
    stdout_text = stdout_b.decode("utf-8", errors="replace")
    result_obj = None
    for line in stdout_text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
            if isinstance(ev, dict) and ev.get("event") == "result":
                result_obj = ev.get("result")
        except ValueError:
            continue

    if proc.returncode != 0 or not isinstance(result_obj, dict):
        err_msg = stderr_b.decode("utf-8", errors="replace").strip()[:300]
        return {
            "error": f"agy_exit_{proc.returncode}",
            "detail": err_msg,
            "request_id": request_id,
            "baseline_model": model_id,
        }

    dur_sec = result_obj.get("duration_seconds")
    neon_ms = round(float(dur_sec) * 1000) if isinstance(dur_sec, (int, float)) else wall_ms
    fast_event = trace.get("event") or {}
    fast_ms = int(fast_event.get("total_ms") or 0)
    speedup = round(neon_ms / fast_ms, 2) if fast_ms > 0 else None
    diff_ms = neon_ms - fast_ms

    comp = {
        "request_id": request_id,
        "ts": datetime.now(timezone.utc).isoformat(),
        "baseline_model": model_id,
        "conversation_id": str(result_obj.get("conversation_id", "")),
        "status": str(result_obj.get("status", "UNKNOWN")),
        "neon_elapsed_ms": neon_ms,
        "fast_elapsed_ms": fast_ms,
        "elapsed_diff_ms": diff_ms,
        "speedup_ratio": speedup,
        "neon_num_turns": int(result_obj.get("num_turns") or 1),
        "neon_usage": result_obj.get("usage") or {},
        "fast_usage": {
            "decision": fast_event.get("decision_usage") or {},
            "worker": fast_event.get("worker_usage") or {},
        },
        "neon_response": str(result_obj.get("response") or "")[:40000],
        "fast_response": str(trace.get("answer") or ""),
        "fast_diffs": "\n\n".join(
            str(m.get("diff") or "") for m in (trace.get("files_modified") or []) if isinstance(m, dict) and m.get("diff")
        )[:20000],
        "used_pre_edit_snapshot": used_pre_edit_snapshot,
        "files_compared": [item["path"] for item in ok_items],
    }
    return save_comparison(config, comp)
