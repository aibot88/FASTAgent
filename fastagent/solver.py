import asyncio
import json
import math
import time
import anyio
from fastagent.reader import read_one
from fastagent.reducer import (
    chat_json_detailed,
    make_async_client,
    resolve_api_key,
    valid_base_url,
)
from fastagent.telemetry import new_request_id, record_run

DECISION_SYSTEM_PROMPT = (
    "You are a model router, not a task solver. Classify whether the task sits in DeepSeek V4.1 Flash MAX's "
    "verified sweet spot or must stay in Gemini Neon.\n"
    "Routes:\n"
    '- "deepseek": scoped code implementation, single/few-file bug fix, unit test writing, algorithm/script writing, '
    "high-recall security clue scanning or CTF exploration, literature/document summarization, translation, plain-text drafting.\n"
    '- "neon": system or multi-agent architecture design, security false-positive triage or complex exploit/patch verification, '
    "complex data or spreadsheet analysis, GUI/browser/host-tool/write actions, unclear scope, or frontier deep reasoning.\n"
    'Return ONLY JSON: {"route":"deepseek|neon","confidence":0.0,"reason":"short reason in <=20 words"}.'
)

WORKER_SYSTEM_PROMPT = (
    "Solve the task accurately using ONLY the provided numbered file excerpts and context. "
    "Never invent file contents, symbols, or line numbers; cite exact path:L<start>-L<end> spans where applicable. "
    "If required evidence or local write/command tools are missing, return insufficient_context. "
    'Return ONLY JSON: {"status":"ok|insufficient_context|failed","answer":"concise high-signal result",'
    '"citations":["path:L10-L20"],"caveats":"uncertainty or verification notes"}.'
)


def _parse_decision(parsed: dict | None) -> tuple[str, float, str] | None:
    if not isinstance(parsed, dict):
        return None
    route = parsed.get("route")
    conf = parsed.get("confidence")
    reason = parsed.get("reason")
    if (
        route not in {"deepseek", "neon"}
        or type(conf) not in (int, float)
        or not math.isfinite(conf)
        or not 0 <= conf <= 1
        or not isinstance(reason, str)
    ):
        return None
    return route, float(conf), reason[:300]


async def fast_solve(
    task: str,
    config: dict,
    files: list[str | dict] | None = None,
    context: str = "",
    skip_decision: bool = False,
) -> dict:
    start = time.monotonic()
    request_id = new_request_id()
    clean_task = str(task or "").strip()
    file_specs = list(files or [])[: int(config.get("max_files_per_batch", 50))]

    def _finish(resp: dict, extra_event: dict | None = None, trace_data: dict | None = None) -> dict:
        total_ms = round((time.monotonic() - start) * 1000)
        resp["request_id"] = request_id
        resp["elapsed_ms"] = total_ms
        w_usage = resp.get("worker_usage") or {}
        d_usage = resp.get("decision_usage") or {}
        ev = {
            "request_id": request_id,
            "tool": "fast_solve",
            "route": resp.get("route", "neon"),
            "status": resp.get("status", "local_required"),
            "model": resp.get("model", ""),
            "decision": resp.get("decision", ""),
            "confidence": resp.get("confidence"),
            "reason": resp.get("reason", ""),
            "decision_effort": resp.get("decision_effort", ""),
            "worker_effort": resp.get("worker_effort", ""),
            "total_ms": total_ms,
            "files_requested": len(files or []),
            "files_read": resp.get("files_read", 0),
            "reasoning_tokens": w_usage.get("reasoning_tokens", d_usage.get("reasoning_tokens", 0)),
            "completion_tokens": w_usage.get("completion_tokens", d_usage.get("completion_tokens", 0)),
            "prompt_tokens": (w_usage.get("prompt_tokens", 0) + d_usage.get("prompt_tokens", 0)),
            "decision_usage": d_usage,
            "worker_usage": w_usage,
            "error": resp.get("error"),
        }
        if extra_event:
            ev.update(extra_event)
        record_run(config, ev, trace_data)
        return resp

    if not clean_task or len(clean_task) > 8000:
        return _finish(
            {"route": "neon", "status": "local_required", "error": "invalid_or_oversized_task"},
            trace_data={"task": clean_task[:2000], "file_specs": file_specs},
        )

    llm_cfg = config.get("llm", {})
    if not llm_cfg.get("enabled", True):
        return _finish(
            {"route": "neon", "status": "local_required", "error": "llm_disabled"},
            trace_data={"task": clean_task, "file_specs": file_specs},
        )

    api_key = resolve_api_key(llm_cfg)
    if not api_key:
        return _finish(
            {"route": "neon", "status": "local_required", "error": "unconfigured"},
            trace_data={"task": clean_task, "file_specs": file_specs},
        )

    base_url = str(llm_cfg.get("base_url", "https://api.deepseek.com")).rstrip("/")
    if not valid_base_url(base_url, bool(llm_cfg.get("allow_local_http", False))):
        return _finish(
            {"route": "neon", "status": "local_required", "error": "invalid_base_url"},
            trace_data={"task": clean_task, "file_specs": file_specs},
        )

    io_t0 = time.monotonic()
    max_file_bytes = int(config.get("max_file_bytes", 524288))
    max_batch_bytes = int(config.get("max_batch_bytes", 2097152))
    ok_items: list[dict] = []
    file_errors: list[dict] = []
    running_bytes = 0
    if file_specs:
        read_results = await asyncio.gather(
            *(anyio.to_thread.run_sync(read_one, spec, max_file_bytes) for spec in file_specs)
        )
        for r in read_results:
            if r.get("status") == "ok":
                if running_bytes + r["bytes"] <= max_batch_bytes or not ok_items:
                    ok_items.append(r)
                    running_bytes += r["bytes"]
                else:
                    file_errors.append({"path": r.get("path", ""), "status": "batch_byte_limit"})
            else:
                file_errors.append({"path": r.get("path", ""), "status": r.get("status", "error")})
    local_io_ms = round((time.monotonic() - io_t0) * 1000)

    model = str(llm_cfg.get("model", "deepseek-flash"))
    decision_effort = str(llm_cfg.get("decision_effort", "low"))
    worker_effort = str(llm_cfg.get("worker_effort") or llm_cfg.get("reasoning_effort", "max"))
    decision_max_tokens = int(llm_cfg.get("decision_max_tokens", 2048))
    worker_max_tokens = int(llm_cfg.get("worker_max_tokens") or llm_cfg.get("max_tokens", 16384))
    min_confidence = float(llm_cfg.get("min_confidence", 0.7))
    max_result_chars = int(llm_cfg.get("max_result_chars", 40000))
    timeout = float(llm_cfg.get("timeout_seconds", 120))
    url = f"{base_url}/chat/completions"

    decision_route = "deepseek"
    decision_conf = 1.0
    decision_reason = "decision_skipped"
    decision_usage: dict[str, int] = {}
    decision_meta: dict = {}
    worker_meta: dict = {}

    async with make_async_client(llm_cfg, timeout) as client:
        if not skip_decision:
            meta_payload = json.dumps(
                {
                    "task": clean_task,
                    "context_chars": len(context or ""),
                    "files": [
                        {
                            "path": item["path"],
                            "total_lines": item["total_lines"],
                            "bytes": item["bytes"],
                        }
                        for item in ok_items
                    ],
                },
                ensure_ascii=False,
            )
            parsed_dec, decision_usage, dec_err, decision_meta = await chat_json_detailed(
                client=client,
                url=url,
                api_key=api_key,
                model=model,
                system_prompt=DECISION_SYSTEM_PROMPT,
                user_prompt=meta_payload,
                effort=decision_effort,
                max_tokens=decision_max_tokens,
                timeout=timeout,
            )
            parsed_tuple = _parse_decision(parsed_dec)
            if dec_err is not None or parsed_tuple is None:
                return _finish(
                    {
                        "route": "neon",
                        "status": "local_required",
                        "model": model,
                        "decision_effort": decision_effort,
                        "decision_usage": decision_usage,
                        "error": f"decision_{dec_err or 'invalid'}",
                        "files_read": len(ok_items),
                        "file_errors": file_errors,
                    },
                    extra_event={
                        "local_io_ms": local_io_ms,
                        "decision_ms": decision_meta.get("elapsed_ms", 0),
                        "decision_ttfb_ms": decision_meta.get("ttfb_ms"),
                        "total_input_bytes": running_bytes,
                    },
                    trace_data={
                        "task": clean_task,
                        "context_preview": (context or "")[:4000],
                        "file_specs": file_specs,
                        "files_resolved": [i["path"] for i in ok_items],
                        "file_errors": file_errors,
                        "decision_reasoning": decision_meta.get("reasoning_text", ""),
                        "decision_raw": decision_meta.get("raw_content", ""),
                    },
                )
            decision_route, decision_conf, decision_reason = parsed_tuple
            if decision_route == "neon" or decision_conf < min_confidence:
                return _finish(
                    {
                        "route": "neon",
                        "status": "local_required",
                        "model": model,
                        "decision": decision_route,
                        "confidence": decision_conf,
                        "reason": decision_reason,
                        "decision_effort": decision_effort,
                        "decision_usage": decision_usage,
                        "error": "low_confidence" if decision_route != "neon" else None,
                        "files_read": len(ok_items),
                        "file_errors": file_errors,
                    },
                    extra_event={
                        "local_io_ms": local_io_ms,
                        "decision_ms": decision_meta.get("elapsed_ms", 0),
                        "decision_ttfb_ms": decision_meta.get("ttfb_ms"),
                        "total_input_bytes": running_bytes,
                    },
                    trace_data={
                        "task": clean_task,
                        "context_preview": (context or "")[:4000],
                        "file_specs": file_specs,
                        "files_resolved": [i["path"] for i in ok_items],
                        "file_errors": file_errors,
                        "decision_reasoning": decision_meta.get("reasoning_text", ""),
                    },
                )

        parts = [f"Task:\n{clean_task}"]
        if context and context.strip():
            parts.append(f"Context:\n{context.strip()}")
        for item in ok_items:
            parts.append(f"=== FILE: {item['path']} ===\n{item['content']}")
        worker_prompt = "\n\n".join(parts)

        parsed_work, worker_usage, work_err, worker_meta = await chat_json_detailed(
            client=client,
            url=url,
            api_key=api_key,
            model=model,
            system_prompt=WORKER_SYSTEM_PROMPT,
            user_prompt=worker_prompt,
            effort=worker_effort,
            max_tokens=worker_max_tokens,
            timeout=timeout,
        )

    worker_timings = {
        "local_io_ms": local_io_ms,
        "decision_ms": decision_meta.get("elapsed_ms", 0),
        "decision_ttfb_ms": decision_meta.get("ttfb_ms"),
        "worker_ms": worker_meta.get("elapsed_ms", 0),
        "worker_ttfb_ms": worker_meta.get("ttfb_ms"),
        "worker_first_content_ms": worker_meta.get("first_content_ms"),
        "tok_per_s": worker_meta.get("tok_per_s", 0.0),
        "total_input_bytes": running_bytes,
    }

    if work_err is not None or not isinstance(parsed_work, dict):
        return _finish(
            {
                "route": "neon",
                "status": "local_required",
                "model": model,
                "decision": decision_route,
                "confidence": decision_conf,
                "reason": decision_reason,
                "decision_effort": decision_effort,
                "worker_effort": worker_effort,
                "decision_usage": decision_usage,
                "worker_usage": worker_usage,
                "error": f"worker_{work_err or 'invalid'}",
                "files_read": len(ok_items),
                "file_errors": file_errors,
            },
            extra_event=worker_timings,
            trace_data={
                "task": clean_task,
                "context_preview": (context or "")[:4000],
                "file_specs": file_specs,
                "files_resolved": [i["path"] for i in ok_items],
                "file_errors": file_errors,
                "decision_reasoning": decision_meta.get("reasoning_text", ""),
                "worker_reasoning": worker_meta.get("reasoning_text", ""),
                "worker_raw": worker_meta.get("raw_content", ""),
            },
        )

    w_status = parsed_work.get("status")
    answer = parsed_work.get("answer")
    if w_status != "ok" or not isinstance(answer, str) or not answer.strip():
        err_code = f"worker_{w_status}" if w_status in {"insufficient_context", "failed"} else "worker_invalid_response"
        return _finish(
            {
                "route": "neon",
                "status": "local_required",
                "model": model,
                "decision": decision_route,
                "confidence": decision_conf,
                "reason": decision_reason,
                "decision_effort": decision_effort,
                "worker_effort": worker_effort,
                "decision_usage": decision_usage,
                "worker_usage": worker_usage,
                "error": err_code,
                "files_read": len(ok_items),
                "file_errors": file_errors,
            },
            extra_event=worker_timings,
            trace_data={
                "task": clean_task,
                "context_preview": (context or "")[:4000],
                "file_specs": file_specs,
                "files_resolved": [i["path"] for i in ok_items],
                "file_errors": file_errors,
                "decision_reasoning": decision_meta.get("reasoning_text", ""),
                "worker_reasoning": worker_meta.get("reasoning_text", ""),
                "answer": str(answer or ""),
            },
        )

    truncated = len(answer) > max_result_chars
    final_answer = answer[:max_result_chars]
    final_status = "partial" if truncated else "ok"
    citations = parsed_work.get("citations")
    clean_citations = [str(c) for c in citations] if isinstance(citations, list) else []
    caveats = str(parsed_work.get("caveats", "") or "")

    return _finish(
        {
            "route": "deepseek",
            "status": final_status,
            "model": model,
            "decision": decision_route,
            "confidence": decision_conf,
            "reason": decision_reason,
            "decision_effort": decision_effort,
            "worker_effort": worker_effort,
            "decision_usage": decision_usage,
            "worker_usage": worker_usage,
            "answer": final_answer,
            "citations": clean_citations,
            "caveats": caveats,
            "truncated": truncated,
            "files_read": len(ok_items),
            "file_errors": file_errors,
        },
        extra_event=worker_timings,
        trace_data={
            "task": clean_task,
            "context_preview": (context or "")[:4000],
            "file_specs": file_specs,
            "files_resolved": [i["path"] for i in ok_items],
            "file_errors": file_errors,
            "decision_reasoning": decision_meta.get("reasoning_text", ""),
            "worker_reasoning": worker_meta.get("reasoning_text", ""),
            "answer": final_answer,
            "citations": clean_citations,
            "caveats": caveats,
        },
    )
