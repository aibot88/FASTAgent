import asyncio
import re
import time
from pathlib import Path
import anyio
from fastagent.config import is_sensitive_path
from fastagent.reducer import reduce_items
from fastagent.telemetry import new_request_id, record_run

RANGE_RE = re.compile(r"^(.*):(\d+)-(\d+)$")


def parse_file_spec(spec: str | dict) -> tuple[str, int | None, int | None]:
    if isinstance(spec, dict):
        raw_path = str(spec.get("path", "")).strip()
        start = spec.get("start_line")
        end = spec.get("end_line")
        return (
            raw_path,
            int(start) if start is not None else None,
            int(end) if end is not None else None,
        )
    text = str(spec).strip()
    m = RANGE_RE.match(text)
    if m:
        candidate = Path(m.group(1)).expanduser()
        if candidate.exists() or not Path(text).expanduser().exists():
            return m.group(1), int(m.group(2)), int(m.group(3))
    return text, None, None


def read_one(spec: str | dict, max_file_bytes: int) -> dict:
    raw_path, start_line, end_line = parse_file_spec(spec)
    if not raw_path:
        return {"path": "", "status": "invalid_path"}
    try:
        p = Path(raw_path).expanduser().resolve()
    except (OSError, RuntimeError, ValueError):
        return {"path": raw_path, "status": "invalid_path"}
    if is_sensitive_path(p):
        return {"path": str(p), "status": "denied_sensitive"}
    if not p.exists():
        return {"path": str(p), "status": "missing"}
    if not p.is_file():
        return {"path": str(p), "status": "not_a_file"}
    try:
        with p.open("rb") as f:
            raw = f.read(max_file_bytes + 1)
    except OSError:
        return {"path": str(p), "status": "read_error"}
    file_truncated = len(raw) > max_file_bytes
    if file_truncated:
        raw = raw[:max_file_bytes]
    if b"\x00" in raw[:4096]:
        return {"path": str(p), "status": "binary_skipped"}
    text = raw.decode("utf-8", errors="replace")
    all_lines = text.splitlines()
    total_lines = len(all_lines)
    if start_line is not None or end_line is not None:
        s = max(1, start_line or 1)
        e = min(total_lines, end_line or total_lines)
        if s > total_lines:
            selected = []
        else:
            selected = [(i, all_lines[i - 1]) for i in range(s, e + 1)]
    else:
        selected = [(i, line) for i, line in enumerate(all_lines, 1)]
    formatted = "\n".join(f"L{n}: {line}" for n, line in selected)
    return {
        "path": str(p),
        "status": "ok",
        "total_lines": total_lines,
        "returned_lines": len(selected),
        "bytes": len(formatted.encode("utf-8")),
        "truncated": file_truncated,
        "content": formatted,
    }


def _fit_raw_budget(ok_items: list[dict], raw_limit: int) -> tuple[list[dict], bool]:
    total = sum(i["bytes"] for i in ok_items)
    if total <= raw_limit:
        return ok_items, False
    if not ok_items:
        return [], False
    per_file = max(400, raw_limit // len(ok_items))
    fitted: list[dict] = []
    for item in ok_items:
        content = item["content"]
        encoded = content.encode("utf-8")
        if len(encoded) > per_file:
            clipped = encoded[:per_file].decode("utf-8", errors="ignore")
            last_nl = clipped.rfind("\n")
            if last_nl > 0:
                clipped = clipped[:last_nl]
            new_item = dict(item)
            new_item["content"] = clipped + "\n... [truncated]"
            new_item["bytes"] = len(new_item["content"].encode("utf-8"))
            new_item["truncated"] = True
            fitted.append(new_item)
        else:
            fitted.append(item)
    return fitted, True


async def batch_read(
    files: list[str | dict],
    config: dict,
    query: str = "",
    max_raw_bytes: int = 0,
    force_mode: str = "auto",
    record_telemetry: bool = True,
) -> dict:
    start = time.monotonic()
    request_id = new_request_id()
    max_files = int(config.get("max_files_per_batch", 50))
    max_file_bytes = int(config.get("max_file_bytes", 524288))
    raw_limit = int(max_raw_bytes) if max_raw_bytes and max_raw_bytes > 0 else int(config.get("max_raw_bytes", 40000))
    selected_specs = list(files)[:max_files]
    skipped_overflow = max(0, len(files) - max_files)

    io_t0 = time.monotonic()
    results = await asyncio.gather(
        *(anyio.to_thread.run_sync(read_one, spec, max_file_bytes) for spec in selected_specs)
    )
    local_io_ms = round((time.monotonic() - io_t0) * 1000)

    ok_items = [r for r in results if r.get("status") == "ok"]
    errors = [{"path": r.get("path", ""), "status": r.get("status", "error")} for r in results if r.get("status") != "ok"]
    total_raw_bytes = sum(r["bytes"] for r in ok_items)

    should_reduce = (force_mode == "reduce") or (
        force_mode == "auto" and total_raw_bytes > raw_limit and bool(query.strip())
    )

    if should_reduce and ok_items:
        reduced, reducer_status = await reduce_items(ok_items, query.strip(), config)
        if reduced is not None:
            total_ms = round((time.monotonic() - start) * 1000)
            timings = reduced.get("timings") or {}
            usage = reduced["usage"]
            resp = {
                "request_id": request_id,
                "mode": "reduced",
                "model": reduced.get("model", ""),
                "worker_effort": reduced.get("effort", ""),
                "query": query.strip(),
                "total_raw_bytes": total_raw_bytes,
                "files_requested": len(files),
                "files_read": len(ok_items),
                "skipped_overflow": skipped_overflow,
                "findings": reduced["findings"],
                "chunks_total": reduced["chunks_total"],
                "chunks_succeeded": reduced["chunks_succeeded"],
                "reducer_usage": usage,
                "errors": errors,
                "elapsed_ms": total_ms,
            }
            if record_telemetry:
                record_run(
                    config,
                    {
                        "request_id": request_id,
                        "tool": "batch_read",
                        "route": "deepseek",
                        "mode": "reduced",
                        "status": "ok",
                        "model": reduced.get("model", ""),
                        "worker_effort": reduced.get("effort", ""),
                        "total_ms": total_ms,
                        "local_io_ms": local_io_ms,
                        "worker_ms": timings.get("elapsed_ms"),
                        "worker_ttfb_ms": timings.get("ttfb_ms"),
                        "worker_first_content_ms": timings.get("first_content_ms"),
                        "tok_per_s": timings.get("tok_per_s", 0.0),
                        "total_input_bytes": total_raw_bytes,
                        "files_requested": len(files),
                        "files_read": len(ok_items),
                        "reasoning_tokens": usage.get("reasoning_tokens", 0),
                        "completion_tokens": usage.get("completion_tokens", 0),
                        "prompt_tokens": usage.get("prompt_tokens", 0),
                        "worker_usage": usage,
                    },
                    {
                        "query": query.strip(),
                        "file_specs": selected_specs,
                        "files_resolved": [i["path"] for i in ok_items],
                        "file_errors": errors,
                        "findings": reduced["findings"],
                        "chunk_reasoning": reduced.get("chunk_reasoning", []),
                        "timings": timings,
                    },
                )
            return resp
        fitted, was_truncated = _fit_raw_budget(ok_items, raw_limit)
        total_ms = round((time.monotonic() - start) * 1000)
        mode = "raw_truncated" if was_truncated else "raw"
        resp = {
            "request_id": request_id,
            "mode": mode,
            "reducer_status": reducer_status,
            "total_raw_bytes": total_raw_bytes,
            "files_requested": len(files),
            "files_read": len(ok_items),
            "skipped_overflow": skipped_overflow,
            "truncated": was_truncated or any(i["truncated"] for i in fitted),
            "files": fitted,
            "errors": errors,
            "elapsed_ms": total_ms,
        }
        if record_telemetry:
            record_run(
                config,
                {
                    "request_id": request_id,
                    "tool": "batch_read",
                    "route": "local",
                    "mode": mode,
                    "status": "ok",
                    "total_ms": total_ms,
                    "local_io_ms": local_io_ms,
                    "total_input_bytes": total_raw_bytes,
                    "files_requested": len(files),
                    "files_read": len(ok_items),
                    "error": f"reducer_{reducer_status}",
                },
                {
                    "query": query.strip(),
                    "file_specs": selected_specs,
                    "files_resolved": [i["path"] for i in ok_items],
                    "file_errors": errors,
                },
            )
        return resp

    if force_mode == "raw":
        budget = int(config.get("max_batch_bytes", 2097152))
        fitted, was_truncated = _fit_raw_budget(ok_items, budget)
    else:
        fitted, was_truncated = _fit_raw_budget(ok_items, raw_limit)

    total_ms = round((time.monotonic() - start) * 1000)
    mode = "raw_truncated" if was_truncated else "raw"
    if record_telemetry:
        record_run(
            config,
            {
                "request_id": request_id,
                "tool": "batch_read",
                "route": "local",
                "mode": mode,
                "status": "ok",
                "total_ms": total_ms,
                "local_io_ms": local_io_ms,
                "total_input_bytes": total_raw_bytes,
                "files_requested": len(files),
                "files_read": len(ok_items),
            },
            {
                "query": query.strip(),
                "file_specs": selected_specs,
                "files_resolved": [i["path"] for i in ok_items],
                "file_errors": errors,
            },
        )
    return {
        "request_id": request_id,
        "mode": mode,
        "total_raw_bytes": total_raw_bytes,
        "files_requested": len(files),
        "files_read": len(ok_items),
        "skipped_overflow": skipped_overflow,
        "truncated": was_truncated or any(i["truncated"] for i in fitted),
        "files": fitted,
        "errors": errors,
        "elapsed_ms": total_ms,
    }
