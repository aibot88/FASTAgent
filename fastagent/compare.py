import asyncio
import json
import os
import shutil
import signal
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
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

_COMPARE_JOBS: dict[str, dict[str, Any]] = {}
_COMPARE_TASKS: dict[str, asyncio.Task[Any]] = {}
_COMPARE_PROCS: dict[str, asyncio.subprocess.Process] = {}


def _resolve_agy(config: dict) -> str | None:
    configured = str(config.get("agy_command", "") or "").strip()
    if configured and Path(configured).exists():
        return configured
    return shutil.which("agy")


def _kill_proc_group(proc: asyncio.subprocess.Process | None) -> None:
    if proc is None:
        return
    if os.name == "posix":
        try:
            os.killpg(proc.pid, signal.SIGKILL)
            return
        except (ProcessLookupError, PermissionError, OSError):
            pass
    try:
        proc.kill()
    except (ProcessLookupError, OSError):
        pass


def _public_job_view(job: dict[str, Any]) -> dict[str, Any]:
    elapsed_ms = job.get("elapsed_ms")
    if job.get("status") == "running" and isinstance(job.get("started_monotonic"), (int, float)):
        elapsed_ms = round((time.monotonic() - float(job["started_monotonic"])) * 1000)
    return {
        "cmp_id": job.get("cmp_id", ""),
        "request_id": job.get("request_id", ""),
        "baseline_model": job.get("baseline_model", ""),
        "status": job.get("status", "unknown"),
        "phase": job.get("phase", ""),
        "elapsed_ms": elapsed_ms or 0,
        "chars_received": int(job.get("chars_received") or 0),
        "step_count": int(job.get("step_count") or 0),
        "error": str(job.get("error") or ""),
        "detail": str(job.get("detail") or ""),
        "comparison": job.get("comparison"),
    }


def _prune_finished_jobs() -> None:
    finished = [
        (cid, j.get("started_monotonic", 0.0))
        for cid, j in _COMPARE_JOBS.items()
        if j.get("status") != "running"
    ]
    if len(finished) <= 40:
        return
    finished.sort(key=lambda x: x[1])
    for cid, _ in finished[: len(finished) - 40]:
        _COMPARE_JOBS.pop(cid, None)


def _clip_numbered_content(formatted: str, max_bytes: int) -> tuple[str, int, bool]:
    enc = formatted.encode("utf-8")
    if len(enc) <= max_bytes:
        return formatted, len(enc), False
    clipped = enc[:max_bytes].decode("utf-8", errors="ignore")
    last_nl = clipped.rfind("\n")
    if last_nl > 0:
        clipped = clipped[:last_nl]
    out = clipped + "\n... [truncated for comparison budget]"
    return out, len(out.encode("utf-8")), True


async def run_neon_compare(
    request_id: str,
    config: dict,
    baseline_model: str = "gemini-4-neon-xhigh",
    cmp_id: str = "",
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    proc_register_cb: Callable[[asyncio.subprocess.Process], None] | None = None,
    timeout_seconds: int = 600,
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
    compare_budget = min(int(config.get("max_batch_bytes", 2097152)), 180000)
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

    per_file_cap = max(8000, compare_budget // max(1, len(file_specs))) if file_specs else compare_budget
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
                clipped_text, b_len, was_clipped = _clip_numbered_content(formatted, per_file_cap)
                if running + b_len <= compare_budget or not ok_items:
                    ok_items.append(
                        {
                            "path": resolved_key,
                            "status": "ok",
                            "total_lines": total_lines,
                            "returned_lines": len(selected),
                            "bytes": b_len,
                            "truncated": bool(snap.get("truncated")) or was_clipped,
                            "content": clipped_text,
                        }
                    )
                    running += b_len
            else:
                newly_created_files.append(str(snap.get("rel_path") or resolved_key))
        else:
            disk_specs.append(spec)

    if disk_specs and running < compare_budget:
        read_results = await asyncio.gather(
            *(anyio.to_thread.run_sync(read_one, spec, max_file_bytes) for spec in disk_specs)
        )
        for r in read_results:
            if r.get("status") != "ok":
                continue
            clipped_text, b_len, was_clipped = _clip_numbered_content(r.get("content", ""), per_file_cap)
            if running + b_len <= compare_budget or not ok_items:
                item = dict(r)
                item["content"] = clipped_text
                item["bytes"] = b_len
                item["truncated"] = bool(r.get("truncated")) or was_clipped
                ok_items.append(item)
                running += b_len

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
        "--print-timeout",
        f"{int(timeout_seconds)}s",
        "--print",
        prompt,
    ]

    sub_kwargs: dict[str, Any] = {
        "stdin": asyncio.subprocess.DEVNULL,
        "stdout": asyncio.subprocess.PIPE,
        "stderr": asyncio.subprocess.PIPE,
        "start_new_session": (os.name == "posix"),
        "limit": 4 * 1024 * 1024,
    }
    if cwd_text and Path(cwd_text).is_dir():
        sub_kwargs["cwd"] = cwd_text

    t0 = time.monotonic()
    proc: asyncio.subprocess.Process | None = None
    try:
        proc = await asyncio.create_subprocess_exec(*cmd, **sub_kwargs)
    except OSError:
        return {"error": "agy_launch_failed", "request_id": request_id, "baseline_model": model_id}

    if proc_register_cb is not None:
        proc_register_cb(proc)

    result_obj = None
    stderr_b = b""
    chars_received = 0
    step_count = 0

    try:
        if getattr(proc, "stdout", None) is not None:
            async def _read_stream() -> None:
                nonlocal result_obj, stderr_b, chars_received, step_count
                assert proc is not None and proc.stdout is not None
                while True:
                    raw_line = await proc.stdout.readline()
                    if not raw_line:
                        break
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    try:
                        ev = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(ev, dict):
                        continue
                    ev_type = ev.get("event")
                    if ev_type == "init":
                        if progress_cb is not None:
                            progress_cb({"phase": "initialized"})
                    elif ev_type == "step_update":
                        step_count += 1
                        su = ev.get("step_update") or {}
                        delta = su.get("text_delta") or ""
                        if isinstance(delta, str):
                            chars_received += len(delta)
                        phase = str(su.get("step_type") or "running")
                        if progress_cb is not None:
                            progress_cb(
                                {
                                    "phase": phase,
                                    "chars_received": chars_received,
                                    "step_count": step_count,
                                }
                            )
                    elif ev_type == "result":
                        result_obj = ev.get("result")
                if getattr(proc, "stderr", None) is not None:
                    stderr_b = await proc.stderr.read()
                await proc.wait()

            await asyncio.wait_for(_read_stream(), timeout=float(timeout_seconds))
        else:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=float(timeout_seconds))
            stdout_text = stdout_b.decode("utf-8", errors="replace")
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
    except asyncio.CancelledError:
        _kill_proc_group(proc)
        try:
            await proc.wait()
        except Exception:
            pass
        raise
    except asyncio.TimeoutError:
        _kill_proc_group(proc)
        try:
            await proc.wait()
        except Exception:
            pass
        return {"error": "neon_timeout", "request_id": request_id, "baseline_model": model_id}

    wall_ms = round((time.monotonic() - t0) * 1000)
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

    comp: dict[str, Any] = {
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
    if cmp_id:
        comp["cmp_id"] = cmp_id
    return save_comparison(config, comp)


def start_neon_compare(
    request_id: str,
    config: dict,
    baseline_model: str = "gemini-4-neon-xhigh",
) -> dict[str, Any]:
    model_id = str(baseline_model or "gemini-4-neon-xhigh").strip()
    if model_id not in ALLOWED_BASELINE_MODELS:
        return {"error": "unsupported_baseline_model", "baseline_model": model_id}

    trace = get_trace(config, request_id)
    if trace.get("error"):
        return trace

    task_text = str(trace.get("task") or trace.get("query") or "").strip()
    if not task_text:
        return {"error": "no_comparable_task", "request_id": request_id}

    if not _resolve_agy(config):
        return {"error": "agy_cli_not_found", "request_id": request_id}

    for job in _COMPARE_JOBS.values():
        if (
            job.get("request_id") == request_id
            and job.get("baseline_model") == model_id
            and job.get("status") == "running"
        ):
            return _public_job_view(job)

    cmp_id = uuid.uuid4().hex[:8]
    job_entry: dict[str, Any] = {
        "cmp_id": cmp_id,
        "request_id": request_id,
        "baseline_model": model_id,
        "status": "running",
        "phase": "starting",
        "started_monotonic": time.monotonic(),
        "elapsed_ms": 0,
        "chars_received": 0,
        "step_count": 0,
        "error": "",
        "detail": "",
        "comparison": None,
    }
    _COMPARE_JOBS[cmp_id] = job_entry

    def _on_progress(update: dict[str, Any]) -> None:
        if job_entry.get("status") != "running":
            return
        if "phase" in update:
            job_entry["phase"] = str(update["phase"])
        if "chars_received" in update:
            job_entry["chars_received"] = int(update["chars_received"])
        if "step_count" in update:
            job_entry["step_count"] = int(update["step_count"])

    def _on_proc(proc: asyncio.subprocess.Process) -> None:
        _COMPARE_PROCS[cmp_id] = proc

    async def _runner() -> None:
        try:
            res = await run_neon_compare(
                request_id=request_id,
                config=config,
                baseline_model=model_id,
                cmp_id=cmp_id,
                progress_cb=_on_progress,
                proc_register_cb=_on_proc,
            )
            if job_entry.get("status") == "cancelled":
                return
            job_entry["elapsed_ms"] = round((time.monotonic() - float(job_entry["started_monotonic"])) * 1000)
            if res.get("error"):
                job_entry["status"] = "error"
                job_entry["phase"] = "failed"
                job_entry["error"] = str(res["error"])
                job_entry["detail"] = str(res.get("detail") or "")
            else:
                job_entry["status"] = "done"
                job_entry["phase"] = "completed"
                job_entry["comparison"] = res
        except asyncio.CancelledError:
            job_entry["elapsed_ms"] = round((time.monotonic() - float(job_entry["started_monotonic"])) * 1000)
            job_entry["status"] = "cancelled"
            job_entry["phase"] = "cancelled"
        except Exception as exc:
            job_entry["elapsed_ms"] = round((time.monotonic() - float(job_entry["started_monotonic"])) * 1000)
            job_entry["status"] = "error"
            job_entry["phase"] = "failed"
            job_entry["error"] = "compare_internal_error"
            job_entry["detail"] = str(exc)[:300]
        finally:
            _COMPARE_PROCS.pop(cmp_id, None)
            _COMPARE_TASKS.pop(cmp_id, None)
            _prune_finished_jobs()

    _COMPARE_TASKS[cmp_id] = asyncio.create_task(_runner())
    return _public_job_view(job_entry)


def get_compare_job(cmp_id: str) -> dict[str, Any]:
    job = _COMPARE_JOBS.get(str(cmp_id or "").strip())
    if not job:
        return {"error": "compare_job_not_found", "cmp_id": cmp_id}
    return _public_job_view(job)


def get_active_compare_for_request(request_id: str) -> dict[str, Any] | None:
    rid = str(request_id or "").strip()
    for job in _COMPARE_JOBS.values():
        if job.get("request_id") == rid and job.get("status") == "running":
            return _public_job_view(job)
    return None


async def cancel_neon_compare(cmp_id: str) -> dict[str, Any]:
    cid = str(cmp_id or "").strip()
    job = _COMPARE_JOBS.get(cid)
    if not job:
        return {"error": "compare_job_not_found", "cmp_id": cid}
    if job.get("status") == "running":
        job["status"] = "cancelled"
        job["phase"] = "cancelled"
        job["elapsed_ms"] = round((time.monotonic() - float(job.get("started_monotonic") or time.monotonic())) * 1000)
        proc = _COMPARE_PROCS.pop(cid, None)
        _kill_proc_group(proc)
        task = _COMPARE_TASKS.pop(cid, None)
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
    return _public_job_view(job)
