import asyncio
import json
import math
import os
import re
import time
from pathlib import Path
import anyio
from fastagent.config import is_sensitive_path
from fastagent.editor import edit_file_scoped, make_diff, resolve_scoped_path, write_file_scoped
from fastagent.reader import batch_read as run_batch_read
from fastagent.reader import parse_file_spec, read_one
from fastagent.reducer import (
    chat_json_detailed,
    chat_tools_detailed,
    make_async_client,
    resolve_api_key,
    valid_base_url,
)
from fastagent.repomap import repo_map as run_repo_map
from fastagent.search import batch_grep as run_batch_grep
from fastagent.telemetry import new_request_id, record_run

_HOST_ONLY_BROWSER_RE = re.compile(
    r"(playwright|浏览器|打开网页|点击页面|截图|飞书|lark|zotero|日历|发邮件|邮件|登录账号)",
    re.I,
)
_HOST_ONLY_SHELL_RE = re.compile(
    r"(git\s+push|docker\s+|kubectl|ssh\s+|重启服务|部署到生产|运行终端命令|执行命令)",
    re.I,
)
_SWEET_SPOT_SIGNAL_RE = re.compile(
    r"(code|file|files|bug|fix|test|tests|unittest|pytest|refactor|implement|edit|write|read|"
    r"grep|search|find|scan|audit|summariz|summary|doc|docs|readme|module|function|class|"
    r"script|log|logs|paper|config|diff|patch|cve|vuln|"
    r"代码|文件|函数|类|模块|修复|修补|重构|实现|新增|修改|写入|编辑|测试|单测|扫描|搜索|查找|总结|文档|日志|论文|审计|漏洞|脚本|配置)",
    re.I,
)
_CITE_RE = re.compile(r"([A-Za-z0-9_./-]+\.[A-Za-z0-9_]+:L?\d+(?:-L?\d+)?)")

DECISION_SYSTEM_PROMPT = (
    "You are a model router, not a task solver. Classify whether the task sits in DeepSeek V4.1 Flash MAX's "
    "verified sweet spot or must stay in Gemini Neon.\n"
    "FASTAgent (DeepSeek V4.1 Flash MAX) has internal workspace-scoped file tools "
    "(repo_map, batch_read, batch_grep, edit_file, write_file) and NO terminal/shell/browser/external MCP tools.\n"
    "Routes:\n"
    '- "deepseek": scoped code reading/writing/implementation/refactoring, single/few-file bug fixes, '
    "unit test writing, script writing, bulk codebase/file/log/document reading/searching/summarization/drafting, "
    "or high-recall security clue scanning.\n"
    '- "neon": system/multi-agent architecture design, tasks whose primary work requires terminal/shell/build '
    "execution or browser/external MCP tools, security false-positive triage or complex exploit/patch verification, "
    "complex data/spreadsheet analysis, ambiguous open-ended tasks, or frontier deep reasoning.\n"
    'Return ONLY JSON: {"route":"deepseek|neon","confidence":0.0,"reason":"short reason in <=20 words"}.'
)

AGENT_SYSTEM_PROMPT_RW = (
    "You are FASTAgent running on DeepSeek V4.1 Flash MAX inside a scoped workspace. "
    "You have file exploration tools (repo_map, batch_grep, batch_read) and file modification tools "
    "(edit_file, write_file). You do NOT have terminal/shell/build execution tools.\n"
    "Rules:\n"
    "1. Read files before modifying them; never invent file contents, symbols, or line numbers.\n"
    "2. Prefer repo_map or batch_grep first when exploring an unfamiliar workspace, then batch_read.\n"
    "3. Use edit_file for targeted edits to existing files and write_file for new files or full rewrites.\n"
    "4. Stop calling tools once the task is complete and respond concisely with exact path:L<start>-L<end> "
    "citations, a clear summary of any modified files, and caveats if verification/tests still need to be run by the host."
)

AGENT_SYSTEM_PROMPT_RO = (
    "You are FASTAgent running on DeepSeek V4.1 Flash MAX in read-only mode. "
    "You have file exploration tools (repo_map, batch_grep, batch_read) and NO write or shell tools.\n"
    "Rules:\n"
    "1. Read files before answering; never invent file contents, symbols, or line numbers.\n"
    "2. Prefer repo_map or batch_grep first when exploring an unfamiliar workspace, then batch_read.\n"
    "3. Respond concisely with exact path:L<start>-L<end> citations and clear caveats if anything is missing."
)


def prefilter_task(
    task: str,
    cwd: str,
    files: list | None,
    context: str,
) -> tuple[bool, str]:
    clean_cwd = str(cwd or "").strip()
    has_cwd = bool(clean_cwd and Path(clean_cwd).expanduser().is_dir())
    has_files = bool(files)
    has_bulk_ctx = len(context or "") >= 1200
    if not (has_cwd or has_files or has_bulk_ctx):
        return False, "no_workspace_or_files"
    has_signal = bool(_SWEET_SPOT_SIGNAL_RE.search(task))
    if _HOST_ONLY_BROWSER_RE.search(task) and not has_signal:
        return False, "host_browser_or_external_tool_task"
    if _HOST_ONLY_SHELL_RE.search(task) and not has_signal:
        return False, "host_shell_or_ops_task"
    if has_cwd and not has_files and not has_bulk_ctx and not has_signal:
        return False, "not_code_or_file_sweet_spot"
    return True, "sweet_spot_candidate"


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


def _resolve_in_workspace(raw_path: str, workspace_root: Path | None) -> tuple[Path | None, str | None]:
    clean = str(raw_path or "").strip()
    if workspace_root is None:
        if not clean:
            return None, "missing_path"
        try:
            p = Path(clean).expanduser().resolve()
        except (OSError, RuntimeError, ValueError):
            return None, "invalid_path"
        if is_sensitive_path(p):
            return None, "denied_sensitive"
        return p, None
    root = workspace_root.resolve()
    if not clean or clean == ".":
        return root, None
    try:
        p = Path(clean).expanduser()
        candidate = (root / p).resolve() if not p.is_absolute() else p.resolve()
    except (OSError, RuntimeError, ValueError):
        return None, "invalid_path"
    if not candidate.is_relative_to(root):
        return None, "outside_workspace"
    if ".git" in candidate.parts or is_sensitive_path(candidate):
        return None, "denied_sensitive"
    return candidate, None


def _resolve_file_spec_scoped(spec: str | dict, workspace_root: Path | None) -> tuple[str | dict | None, str | None]:
    raw_path, start_line, end_line = parse_file_spec(spec)
    resolved, err = _resolve_in_workspace(raw_path, workspace_root)
    if err or resolved is None:
        return None, err or "invalid_path"
    if start_line is not None or end_line is not None:
        return {"path": str(resolved), "start_line": start_line, "end_line": end_line}, None
    return str(resolved), None


def _build_tool_schemas(has_workspace: bool, allow_write: bool) -> list[dict]:
    tools: list[dict] = []
    if has_workspace:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "repo_map",
                    "description": "List repository files and top-level symbols inside workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Relative directory path inside workspace, default '.'"},
                            "max_depth": {"type": "integer"},
                            "max_files": {"type": "integer"},
                            "include_symbols": {"type": "boolean"},
                        },
                    },
                },
            }
        )
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "batch_grep",
                    "description": "Search multiple regex/literal patterns concurrently via ripgrep inside workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Relative directory path inside workspace, default '.'"},
                            "patterns": {"type": "array", "items": {"type": "string"}},
                            "glob": {"type": "string"},
                            "max_matches_per_pattern": {"type": "integer"},
                            "context_lines": {"type": "integer"},
                        },
                        "required": ["patterns"],
                    },
                },
            }
        )
    tools.append(
        {
            "type": "function",
            "function": {
                "name": "batch_read",
                "description": "Read multiple local files or line ranges (e.g. 'src/a.py:1-80') with line numbers.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "files": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["files"],
                },
            },
        }
    )
    if has_workspace and allow_write:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "edit_file",
                    "description": "Replace exact target text in an existing workspace file.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "target": {"type": "string"},
                            "replacement": {"type": "string"},
                            "replace_all": {"type": "boolean"},
                        },
                        "required": ["path", "target", "replacement"],
                    },
                },
            }
        )
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "write_file",
                    "description": "Create or overwrite a file inside the workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "content": {"type": "string"},
                            "overwrite": {"type": "boolean"},
                        },
                        "required": ["path", "content"],
                    },
                },
            }
        )
    return tools


def _merge_usage(acc: dict[str, int], delta: dict[str, int]) -> None:
    for k in ("prompt_tokens", "completion_tokens", "total_tokens", "reasoning_tokens"):
        v = delta.get(k)
        if isinstance(v, int) and not isinstance(v, bool):
            acc[k] = acc.get(k, 0) + v


def _compact_args(args: dict) -> dict:
    out: dict = {}
    for k, v in args.items():
        if isinstance(v, str) and len(v) > 240:
            out[k] = v[:240] + "..."
        elif isinstance(v, list):
            out[k] = [str(x)[:120] for x in v[:10]]
        else:
            out[k] = v
    return out


def _derive_solve_stage(resp: dict) -> str:
    if resp.get("decision") == "rule_skip":
        return "rule_skip"
    if resp.get("route") == "deepseek" and resp.get("status") in {"ok", "partial"}:
        return "agent_ok"
    if resp.get("status") == "local_required" and (not resp.get("error") or resp.get("error") == "low_confidence"):
        return "decision_reject"
    return "agent_err"


def _tool_output_preview(name: str, out: dict, max_chars: int = 1200) -> str:
    if not isinstance(out, dict):
        text = str(out)
    elif name == "batch_grep":
        chunks = []
        for m in out.get("matches") or []:
            if isinstance(m, dict):
                chunks.append(f"[{m.get('pattern', '')}] ({m.get('status', '')})\n{str(m.get('output') or '')[:500]}")
        text = "\n\n".join(chunks) if chunks else json.dumps(out, ensure_ascii=False)
    elif name == "batch_read":
        chunks = []
        for fobj in out.get("files") or []:
            if isinstance(fobj, dict):
                chunks.append(f"=== {fobj.get('path', '')} ({fobj.get('returned_lines', 0)} lines) ===\n{str(fobj.get('content') or '')[:350]}")
        text = "\n\n".join(chunks) if chunks else json.dumps(out, ensure_ascii=False)
    elif name == "repo_map":
        lines = []
        for rf in (out.get("files") or [])[:25]:
            if isinstance(rf, dict):
                syms = ", ".join(rf.get("symbols") or [])
                lines.append(f"{rf.get('path', '')} ({rf.get('bytes', 0)} B)" + (f": {syms}" if syms else ""))
        text = "\n".join(lines) if lines else json.dumps(out, ensure_ascii=False)
    elif name in {"edit_file", "write_file"}:
        text = str(out.get("diff") or "") or json.dumps(out, ensure_ascii=False)
    else:
        text = json.dumps(out, ensure_ascii=False)
    if len(text) > max_chars:
        return text[:max_chars] + "\n... [truncated]"
    return text


async def fast_solve(
    task: str,
    config: dict,
    cwd: str = "",
    files: list[str | dict] | None = None,
    context: str = "",
    allow_write: bool = True,
    skip_decision: bool = False,
) -> dict:
    start = time.monotonic()
    request_id = new_request_id()
    clean_task = str(task or "").strip()
    clean_cwd = str(cwd or "").strip()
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
            "stage": _derive_solve_stage(resp),
            "task_preview": " ".join(clean_task.split())[:100],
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
            "turns": resp.get("turns", 0),
            "tool_calls_count": resp.get("tool_calls_count", 0),
            "files_modified_count": len(resp.get("files_modified") or []),
            "allow_write": bool(resp.get("allow_write", False)),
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
            trace_data={"task": clean_task[:2000], "cwd": clean_cwd, "file_specs": file_specs},
        )

    if os.environ.get("FASTAGENT_DISABLE_RECURSION") == "1":
        return _finish(
            {
                "route": "neon",
                "status": "local_required",
                "decision": "rule_skip",
                "reason": "compare_recursion_guard",
            },
            trace_data={"task": clean_task, "cwd": clean_cwd, "file_specs": file_specs},
        )

    workspace_root: Path | None = None
    if clean_cwd:
        try:
            cand = Path(clean_cwd).expanduser().resolve()
            if not cand.is_dir():
                return _finish(
                    {"route": "neon", "status": "local_required", "error": "cwd_not_directory"},
                    trace_data={"task": clean_task, "cwd": clean_cwd, "file_specs": file_specs},
                )
            if is_sensitive_path(cand):
                return _finish(
                    {"route": "neon", "status": "local_required", "error": "denied_sensitive_cwd"},
                    trace_data={"task": clean_task, "cwd": clean_cwd, "file_specs": file_specs},
                )
            workspace_root = cand
        except (OSError, RuntimeError, ValueError):
            return _finish(
                {"route": "neon", "status": "local_required", "error": "invalid_cwd"},
                trace_data={"task": clean_task, "cwd": clean_cwd, "file_specs": file_specs},
            )

    rule_ok, rule_reason = prefilter_task(clean_task, str(workspace_root or ""), file_specs, context)
    if not rule_ok:
        return _finish(
            {
                "route": "neon",
                "status": "local_required",
                "decision": "rule_skip",
                "reason": rule_reason,
                "allow_write": bool(allow_write and workspace_root is not None),
            },
            trace_data={
                "task": clean_task,
                "cwd": str(workspace_root or ""),
                "allow_write": bool(allow_write and workspace_root is not None),
                "rule_reason": rule_reason,
                "context_preview": (context or "")[:4000],
                "file_specs": file_specs,
            },
        )

    llm_cfg = config.get("llm", {})
    if not llm_cfg.get("enabled", True):
        return _finish(
            {"route": "neon", "status": "local_required", "error": "llm_disabled"},
            trace_data={"task": clean_task, "cwd": str(workspace_root or ""), "file_specs": file_specs},
        )

    api_key = resolve_api_key(llm_cfg)
    if not api_key:
        return _finish(
            {"route": "neon", "status": "local_required", "error": "unconfigured"},
            trace_data={"task": clean_task, "cwd": str(workspace_root or ""), "file_specs": file_specs},
        )

    base_url = str(llm_cfg.get("base_url", "https://api.deepseek.com")).rstrip("/")
    if not valid_base_url(base_url, bool(llm_cfg.get("allow_local_http", False))):
        return _finish(
            {"route": "neon", "status": "local_required", "error": "invalid_base_url"},
            trace_data={"task": clean_task, "cwd": str(workspace_root or ""), "file_specs": file_specs},
        )

    io_t0 = time.monotonic()
    max_file_bytes = int(config.get("max_file_bytes", 524288))
    max_batch_bytes = int(config.get("max_batch_bytes", 2097152))
    ok_items: list[dict] = []
    file_errors: list[dict] = []
    running_bytes = 0
    if file_specs:
        scoped_specs: list[str | dict] = []
        for sp in file_specs:
            scoped, sp_err = _resolve_file_spec_scoped(sp, workspace_root)
            if sp_err or scoped is None:
                raw_p, _, _ = parse_file_spec(sp)
                file_errors.append({"path": raw_p, "status": sp_err or "invalid_path"})
            else:
                scoped_specs.append(scoped)
        if scoped_specs:
            read_results = await asyncio.gather(
                *(anyio.to_thread.run_sync(read_one, spec, max_file_bytes) for spec in scoped_specs)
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

    effective_allow_write = bool(allow_write and workspace_root is not None)
    model = str(llm_cfg.get("model", "deepseek-flash"))
    decision_effort = str(llm_cfg.get("decision_effort", "low"))
    worker_effort = str(llm_cfg.get("worker_effort") or llm_cfg.get("reasoning_effort", "max"))
    decision_max_tokens = int(llm_cfg.get("decision_max_tokens", 2048))
    worker_max_tokens = int(llm_cfg.get("worker_max_tokens") or llm_cfg.get("max_tokens", 16384))
    min_confidence = float(llm_cfg.get("min_confidence", 0.7))
    max_result_chars = int(llm_cfg.get("max_result_chars", 40000))
    max_agent_turns = max(1, min(int(llm_cfg.get("max_agent_turns", 10)), 20))
    timeout = float(llm_cfg.get("timeout_seconds", 120))
    total_timeout = float(llm_cfg.get("total_timeout_seconds", 240))
    url = f"{base_url}/chat/completions"

    decision_route = "deepseek"
    decision_conf = 1.0
    decision_reason = "decision_skipped"
    decision_usage: dict[str, int] = {}
    decision_meta: dict = {}

    resolved_files_seen: list[str] = []
    seen_file_set: set[str] = set()

    def _add_seen_file(p_str: str) -> None:
        if p_str and p_str not in seen_file_set:
            seen_file_set.add(p_str)
            resolved_files_seen.append(p_str)

    for item in ok_items:
        _add_seen_file(item["path"])

    worker_usage: dict[str, int] = {}
    turn_reasoning: list[dict] = []
    turns_detail: list[dict] = []
    agent_steps: list[dict] = []
    files_modified: list[dict] = []
    modified_map: dict[str, dict] = {}
    files_before_full: dict[str, dict] = {}
    ttfb_vals: list[int] = []
    fc_vals: list[int] = []
    tps_vals: list[float] = []
    worker_ms_total = 0
    turns_count = 0
    work_err: str | None = None
    work_err_detail = ""
    final_answer = ""
    partial_due_to_turns = False

    async with make_async_client(llm_cfg, timeout) as client:
        if not skip_decision:
            meta_payload = json.dumps(
                {
                    "task": clean_task,
                    "has_cwd": workspace_root is not None,
                    "allow_write": effective_allow_write,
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
                        "allow_write": effective_allow_write,
                        "error": f"decision_{dec_err or 'invalid'}",
                        "files_read": len(resolved_files_seen),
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
                        "cwd": str(workspace_root or ""),
                        "allow_write": effective_allow_write,
                        "rule_reason": rule_reason,
                        "context_preview": (context or "")[:4000],
                        "file_specs": file_specs,
                        "files_resolved": resolved_files_seen,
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
                        "allow_write": effective_allow_write,
                        "error": "low_confidence" if decision_route != "neon" else None,
                        "files_read": len(resolved_files_seen),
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
                        "cwd": str(workspace_root or ""),
                        "allow_write": effective_allow_write,
                        "rule_reason": rule_reason,
                        "context_preview": (context or "")[:4000],
                        "file_specs": file_specs,
                        "files_resolved": resolved_files_seen,
                        "file_errors": file_errors,
                        "decision_reasoning": decision_meta.get("reasoning_text", ""),
                    },
                )

        parts = [f"Task:\n{clean_task}"]
        if workspace_root is not None:
            parts.append(f"Workspace Root:\n{workspace_root}")
        if context and context.strip():
            parts.append(f"Context:\n{context.strip()}")
        for item in ok_items:
            parts.append(f"=== FILE: {item['path']} ===\n{item['content']}")
        user_prompt = "\n\n".join(parts)

        sys_prompt = AGENT_SYSTEM_PROMPT_RW if effective_allow_write else AGENT_SYSTEM_PROMPT_RO
        messages: list[dict] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]
        tools_schema = _build_tool_schemas(workspace_root is not None, effective_allow_write)

        def _snapshot_before_write(raw_path: str) -> None:
            if workspace_root is None:
                return
            resolved, s_err = resolve_scoped_path(raw_path, workspace_root)
            if s_err or resolved is None:
                return
            key = str(resolved)
            if key in files_before_full:
                return
            rel = str(resolved.relative_to(workspace_root.resolve()))
            if resolved.exists() and resolved.is_file():
                try:
                    raw_b = resolved.read_bytes()
                except OSError:
                    return
                if len(raw_b) <= max_file_bytes and b"\x00" not in raw_b:
                    files_before_full[key] = {
                        "existed": True,
                        "rel_path": rel,
                        "content": raw_b.decode("utf-8", errors="replace"),
                    }
            elif not resolved.exists():
                files_before_full[key] = {
                    "existed": False,
                    "rel_path": rel,
                    "content": "",
                }

        async def _execute_subtool(name: str, args: dict) -> tuple[dict, str, str]:
            nonlocal local_io_ms, running_bytes
            t_tool = time.monotonic()
            if name == "repo_map":
                if workspace_root is None:
                    return {"error": "no_workspace"}, "error", "no workspace"
                sub_p, p_err = _resolve_in_workspace(str(args.get("path", ".")), workspace_root)
                if p_err or sub_p is None:
                    return {"error": p_err or "invalid_path"}, "error", p_err or "invalid_path"
                res = await run_repo_map(
                    root=str(sub_p),
                    config=config,
                    max_depth=int(args.get("max_depth", 3)),
                    max_files=int(args.get("max_files", 200)),
                    include_symbols=bool(args.get("include_symbols", True)),
                    record_telemetry=False,
                )
                local_io_ms += round((time.monotonic() - t_tool) * 1000)
                st = "error" if res.get("error") else "ok"
                return res, st, f"{res.get('returned_files', 0)}/{res.get('total_matching_files', 0)} files"

            if name == "batch_grep":
                if workspace_root is None:
                    return {"error": "no_workspace"}, "error", "no workspace"
                sub_p, p_err = _resolve_in_workspace(str(args.get("path", ".")), workspace_root)
                if p_err or sub_p is None:
                    return {"error": p_err or "invalid_path"}, "error", p_err or "invalid_path"
                pats = args.get("patterns") or []
                if not isinstance(pats, list) or not pats:
                    return {"error": "missing_patterns"}, "error", "missing_patterns"
                res = await run_batch_grep(
                    root=str(sub_p),
                    patterns=[str(x) for x in pats],
                    config=config,
                    glob=str(args.get("glob", "") or ""),
                    max_matches_per_pattern=int(args.get("max_matches_per_pattern", 50)),
                    context_lines=int(args.get("context_lines", 2)),
                    query="",
                    record_telemetry=False,
                )
                local_io_ms += round((time.monotonic() - t_tool) * 1000)
                running_bytes += int(res.get("total_bytes") or 0)
                st = "error" if res.get("mode") == "error" else "ok"
                return res, st, f"{len(res.get('matches') or [])} patterns, {res.get('total_bytes', 0)} B"

            if name == "batch_read":
                raw_files = args.get("files") or []
                if not isinstance(raw_files, list) or not raw_files:
                    return {"error": "missing_files"}, "error", "missing_files"
                scoped_list: list[str | dict] = []
                blocked: list[dict] = []
                for rf in raw_files[:20]:
                    sc, sc_err = _resolve_file_spec_scoped(rf, workspace_root)
                    if sc_err or sc is None:
                        blocked.append({"path": str(rf), "status": sc_err or "invalid_path"})
                    else:
                        scoped_list.append(sc)
                if not scoped_list:
                    return {"files": [], "errors": blocked}, "error", f"all blocked ({len(blocked)})"
                res = await run_batch_read(
                    files=scoped_list,
                    config=config,
                    force_mode="raw",
                    record_telemetry=False,
                )
                local_io_ms += round((time.monotonic() - t_tool) * 1000)
                if blocked:
                    res["errors"] = list(res.get("errors") or []) + blocked
                for fobj in res.get("files") or []:
                    if fobj.get("path"):
                        _add_seen_file(str(fobj["path"]))
                running_bytes += int(res.get("total_raw_bytes") or 0)
                return res, "ok", f"{res.get('files_read', 0)} read, {res.get('total_raw_bytes', 0)} B"

            if name == "edit_file":
                if not effective_allow_write or workspace_root is None:
                    return {"status": "write_disabled"}, "error", "write_disabled"
                target_path = str(args.get("path", ""))
                await anyio.to_thread.run_sync(_snapshot_before_write, target_path)
                res = await anyio.to_thread.run_sync(
                    edit_file_scoped,
                    target_path,
                    str(args.get("target", "")),
                    str(args.get("replacement", "")),
                    workspace_root,
                    bool(args.get("replace_all", False)),
                    max_file_bytes,
                )
                local_io_ms += round((time.monotonic() - t_tool) * 1000)
                if res.get("status") == "ok":
                    _add_seen_file(res["path"])
                    modified_map[res["path"]] = {
                        "path": res["path"],
                        "rel_path": res["rel_path"],
                        "action": "edit",
                        "diff": res.get("diff", ""),
                    }
                    return res, "ok", f"edited {res['rel_path']}"
                return res, "error", str(res.get("status", "edit_error"))

            if name == "write_file":
                if not effective_allow_write or workspace_root is None:
                    return {"status": "write_disabled"}, "error", "write_disabled"
                target_path = str(args.get("path", ""))
                await anyio.to_thread.run_sync(_snapshot_before_write, target_path)
                res = await anyio.to_thread.run_sync(
                    write_file_scoped,
                    target_path,
                    str(args.get("content", "")),
                    workspace_root,
                    bool(args.get("overwrite", True)),
                    max_file_bytes,
                )
                local_io_ms += round((time.monotonic() - t_tool) * 1000)
                if res.get("status") == "ok":
                    _add_seen_file(res["path"])
                    modified_map[res["path"]] = {
                        "path": res["path"],
                        "rel_path": res["rel_path"],
                        "action": "write",
                        "diff": res.get("diff", ""),
                    }
                    return res, "ok", f"wrote {res['rel_path']} ({res.get('bytes', 0)} B)"
                return res, "error", str(res.get("status", "write_error"))

            return {"error": f"unknown_tool:{name}"}, "error", f"unknown_tool:{name}"

        for turn_idx in range(1, max_agent_turns + 1):
            remaining_budget = total_timeout - (time.monotonic() - start)
            if remaining_budget <= 1.0:
                work_err = "total_timeout"
                break
            call_timeout = min(timeout, remaining_budget)
            assistant_msg, turn_usage, turn_err, turn_meta = await chat_tools_detailed(
                client=client,
                url=url,
                api_key=api_key,
                model=model,
                messages=messages,
                tools=tools_schema,
                effort=worker_effort,
                max_tokens=worker_max_tokens,
                timeout=call_timeout,
            )
            _merge_usage(worker_usage, turn_usage)
            turns_count += 1
            worker_ms_total += int(turn_meta.get("elapsed_ms") or 0)
            if isinstance(turn_meta.get("ttfb_ms"), int):
                ttfb_vals.append(turn_meta["ttfb_ms"])
            if isinstance(turn_meta.get("first_content_ms"), int):
                fc_vals.append(turn_meta["first_content_ms"])
            if isinstance(turn_meta.get("tok_per_s"), (int, float)) and turn_meta["tok_per_s"] > 0:
                tps_vals.append(float(turn_meta["tok_per_s"]))
            if turn_meta.get("reasoning_text"):
                turn_reasoning.append({"turn": turn_idx, "reasoning": turn_meta["reasoning_text"][:12000]})
            turn_rec = {
                "turn": turn_idx,
                "llm_ms": int(turn_meta.get("elapsed_ms") or 0),
                "ttfb_ms": turn_meta.get("ttfb_ms"),
                "first_content_ms": turn_meta.get("first_content_ms"),
                "tok_per_s": float(turn_meta.get("tok_per_s") or 0.0),
                "prompt_tokens": turn_usage.get("prompt_tokens", 0),
                "completion_tokens": turn_usage.get("completion_tokens", 0),
                "reasoning_tokens": turn_usage.get("reasoning_tokens", 0),
                "finish_reason": turn_meta.get("finish_reason"),
                "tool_io_ms": 0,
                "tool_names": [],
            }
            turns_detail.append(turn_rec)

            if turn_err is not None or assistant_msg is None:
                work_err = turn_err or "empty_response"
                work_err_detail = str(turn_meta.get("error_detail") or "")
                break

            tcs = assistant_msg.get("tool_calls") or []
            if not tcs:
                final_answer = str(assistant_msg.get("content") or "").strip()
                break

            messages.append(assistant_msg)
            for tc in tcs:
                tc_id = str(tc.get("id") or f"call_{turn_idx}")
                fn = tc.get("function") or {}
                fn_name = str(fn.get("name") or "")
                raw_args = str(fn.get("arguments") or "{}")
                t_step = time.monotonic()
                try:
                    parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                    if not isinstance(parsed_args, dict):
                        raise ValueError("arguments must be JSON object")
                except ValueError as exc:
                    tool_out = {"error": f"invalid_arguments:{exc}"}
                    step_status = "error"
                    step_summary = str(tool_out["error"])
                    parsed_args = {}
                else:
                    tool_out, step_status, step_summary = await _execute_subtool(fn_name, parsed_args)

                step_ms = round((time.monotonic() - t_step) * 1000)
                turn_rec["tool_io_ms"] += step_ms
                turn_rec["tool_names"].append(fn_name)
                step_entry: dict = {
                    "turn": turn_idx,
                    "tool": fn_name,
                    "args": _compact_args(parsed_args),
                    "status": step_status,
                    "elapsed_ms": step_ms,
                    "summary": step_summary,
                    "output_preview": _tool_output_preview(fn_name, tool_out),
                }
                if isinstance(tool_out, dict) and tool_out.get("diff"):
                    step_entry["diff"] = str(tool_out["diff"])
                agent_steps.append(step_entry)

                serialized = json.dumps(tool_out, ensure_ascii=False)
                if len(serialized) > 48000:
                    serialized = serialized[:48000] + "\n... [tool output truncated]"
                messages.append({"role": "tool", "tool_call_id": tc_id, "content": serialized})

            if turn_idx == max_agent_turns and not final_answer:
                remaining_budget = total_timeout - (time.monotonic() - start)
                if remaining_budget > 2.0:
                    messages.append(
                        {
                            "role": "user",
                            "content": "Tool turn limit reached. Provide a concise final summary of findings, edits, and caveats now.",
                        }
                    )
                    fin_msg, fin_usage, fin_err, fin_meta = await chat_tools_detailed(
                        client=client,
                        url=url,
                        api_key=api_key,
                        model=model,
                        messages=messages,
                        tools=None,
                        effort=worker_effort,
                        max_tokens=worker_max_tokens,
                        timeout=min(timeout, remaining_budget),
                    )
                    _merge_usage(worker_usage, fin_usage)
                    turns_count += 1
                    worker_ms_total += int(fin_meta.get("elapsed_ms") or 0)
                    turns_detail.append(
                        {
                            "turn": turn_idx + 1,
                            "llm_ms": int(fin_meta.get("elapsed_ms") or 0),
                            "ttfb_ms": fin_meta.get("ttfb_ms"),
                            "first_content_ms": fin_meta.get("first_content_ms"),
                            "tok_per_s": float(fin_meta.get("tok_per_s") or 0.0),
                            "prompt_tokens": fin_usage.get("prompt_tokens", 0),
                            "completion_tokens": fin_usage.get("completion_tokens", 0),
                            "reasoning_tokens": fin_usage.get("reasoning_tokens", 0),
                            "finish_reason": fin_meta.get("finish_reason"),
                            "tool_io_ms": 0,
                            "tool_names": [],
                        }
                    )
                    if fin_meta.get("reasoning_text"):
                        turn_reasoning.append({"turn": turn_idx + 1, "reasoning": fin_meta["reasoning_text"][:12000]})
                    if fin_err is None and fin_msg is not None:
                        final_answer = str(fin_msg.get("content") or "").strip()
                partial_due_to_turns = True

    files_before_trace: dict[str, dict] = {}
    snap_budget = 200000
    for p_str, meta_entry in modified_map.items():
        before_info = files_before_full.get(p_str)
        before_text = before_info["content"] if before_info else ""
        existed_before = before_info["existed"] if before_info else True
        try:
            current_text = Path(p_str).read_text(encoding="utf-8", errors="replace") if Path(p_str).exists() else ""
        except OSError:
            current_text = ""
        meta_entry["diff"] = make_diff(meta_entry["rel_path"], before_text, current_text, max_chars=8000)
        meta_entry["created"] = not existed_before
        if before_info and snap_budget > 0:
            take_cap = min(60000, snap_budget)
            clipped_before = before_text[:take_cap]
            files_before_trace[p_str] = {
                "existed": existed_before,
                "rel_path": before_info["rel_path"],
                "content": clipped_before,
                "truncated": len(before_text) > take_cap,
            }
            snap_budget -= len(clipped_before)

    files_modified = list(modified_map.values())
    worker_timings = {
        "local_io_ms": local_io_ms,
        "decision_ms": decision_meta.get("elapsed_ms", 0),
        "decision_ttfb_ms": decision_meta.get("ttfb_ms"),
        "worker_ms": worker_ms_total,
        "worker_ttfb_ms": ttfb_vals[0] if ttfb_vals else None,
        "worker_first_content_ms": fc_vals[0] if fc_vals else None,
        "tok_per_s": round(sum(tps_vals) / len(tps_vals), 1) if tps_vals else 0.0,
        "total_input_bytes": running_bytes,
    }
    joined_worker_reasoning = "\n\n".join(
        f"[Turn {tr['turn']}]\n{tr['reasoning']}" for tr in turn_reasoning
    )[:24000]

    if work_err is not None or not final_answer:
        err_code = f"worker_{work_err or 'empty_response'}"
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
                "allow_write": effective_allow_write,
                "turns": turns_count,
                "tool_calls_count": len(agent_steps),
                "files_modified": files_modified,
                "error": err_code,
                "error_detail": work_err_detail,
                "files_read": len(resolved_files_seen),
                "file_errors": file_errors,
            },
            extra_event=worker_timings,
            trace_data={
                "task": clean_task,
                "cwd": str(workspace_root or ""),
                "allow_write": effective_allow_write,
                "rule_reason": rule_reason,
                "context_preview": (context or "")[:4000],
                "file_specs": file_specs,
                "files_resolved": resolved_files_seen,
                "file_errors": file_errors,
                "decision_reasoning": decision_meta.get("reasoning_text", ""),
                "worker_reasoning": joined_worker_reasoning,
                "turn_reasoning": turn_reasoning,
                "turns_detail": turns_detail,
                "agent_steps": agent_steps,
                "files_modified": files_modified,
                "files_before": files_before_trace,
            },
        )

    truncated = len(final_answer) > max_result_chars
    clipped_answer = final_answer[:max_result_chars]
    final_status = "partial" if (truncated or partial_due_to_turns) else "ok"
    clean_citations: list[str] = []
    seen_cites: set[str] = set()
    for m in _CITE_RE.findall(clipped_answer):
        if m not in seen_cites:
            seen_cites.add(m)
            clean_citations.append(m)
            if len(clean_citations) >= 30:
                break
    caveats = "Verify code edits with tests/build in Gemini Neon." if files_modified else ""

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
            "allow_write": effective_allow_write,
            "turns": turns_count,
            "tool_calls_count": len(agent_steps),
            "files_modified": files_modified,
            "answer": clipped_answer,
            "citations": clean_citations,
            "caveats": caveats,
            "truncated": truncated,
            "files_read": len(resolved_files_seen),
            "file_errors": file_errors,
        },
        extra_event=worker_timings,
        trace_data={
            "task": clean_task,
            "cwd": str(workspace_root or ""),
            "allow_write": effective_allow_write,
            "rule_reason": rule_reason,
            "context_preview": (context or "")[:4000],
            "file_specs": file_specs,
            "files_resolved": resolved_files_seen,
            "file_errors": file_errors,
            "decision_reasoning": decision_meta.get("reasoning_text", ""),
            "worker_reasoning": joined_worker_reasoning,
            "turn_reasoning": turn_reasoning,
            "turns_detail": turns_detail,
            "agent_steps": agent_steps,
            "files_modified": files_modified,
            "files_before": files_before_trace,
            "answer": clipped_answer,
            "citations": clean_citations,
            "caveats": caveats,
        },
    )
