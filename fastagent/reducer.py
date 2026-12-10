import asyncio
import json
import os
import re
import sqlite3
import subprocess
import time
from pathlib import Path
from urllib.parse import urlparse
import httpx

REDUCER_SYSTEM_PROMPT = (
    "You are a fast, strictly factual code and document evidence extractor. "
    "Given a query and numbered file excerpts (with L<line>: prefixes), extract ONLY "
    "relevant evidence directly supported by the text. Never invent facts, symbols, or line numbers, "
    "and do not make final architectural or security conclusions. "
    'Return ONLY a JSON object: {"relevant": true|false, "hits": [{"file": "...", "lines": "L10-L25", "evidence": "concise factual note or short quote"}]}. '
    'If nothing in the chunk is relevant, return {"relevant": false, "hits": []}.'
)

_KEYCHAIN_CACHE: dict[str, str] = {}
_OPENCODE_CACHE: dict[tuple[str, str], str] = {}
_FENCE_RE = re.compile(r"^```(?:json)?\s*\n(.*?)\n```\s*$", re.S)


def _extract_opencode_key(db_path_str: str, integration_id: str) -> str:
    if not db_path_str or not integration_id:
        return ""
    cache_key = (db_path_str, integration_id)
    if cache_key in _OPENCODE_CACHE:
        return _OPENCODE_CACHE[cache_key]
    try:
        db_path = Path(db_path_str).expanduser().resolve(strict=True)
    except (OSError, RuntimeError, ValueError):
        return ""
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=2.0)
        try:
            row = con.execute(
                "SELECT value FROM credential WHERE integration_id = ? AND active = 1 ORDER BY time_updated DESC LIMIT 1",
                (integration_id,),
            ).fetchone()
        finally:
            con.close()
        if not row or not row[0]:
            return ""
        raw_val = str(row[0]).strip()
        try:
            parsed = json.loads(raw_val)
            if isinstance(parsed, dict):
                val = str(parsed.get("key") or parsed.get("apiKey") or parsed.get("token") or "").strip()
            else:
                val = ""
        except ValueError:
            val = raw_val
        if val:
            _OPENCODE_CACHE[cache_key] = val
        return val
    except (sqlite3.Error, OSError):
        return ""


def resolve_api_key(llm_cfg: dict) -> str:
    for env_key in (llm_cfg.get("api_key_env", ""), llm_cfg.get("fallback_api_key_env", "")):
        if env_key:
            val = os.environ.get(env_key, "").strip()
            if val:
                return val
    cfg_key = str(llm_cfg.get("api_key", "") or "").strip()
    if cfg_key:
        return cfg_key
    service = str(llm_cfg.get("keychain_service", "") or "").strip()
    if service:
        if service in _KEYCHAIN_CACHE:
            return _KEYCHAIN_CACHE[service]
        try:
            proc = subprocess.run(
                ["security", "find-generic-password", "-s", service, "-w"],
                capture_output=True,
                text=True,
                timeout=2,
            )
            if proc.returncode == 0:
                val = proc.stdout.strip()
                if val:
                    _KEYCHAIN_CACHE[service] = val
                    return val
        except (OSError, subprocess.SubprocessError):
            pass
    opencode_db = str(llm_cfg.get("opencode_db_path", "") or "").strip()
    opencode_id = str(llm_cfg.get("opencode_integration_id", "") or "").strip()
    if opencode_db and opencode_id:
        val = _extract_opencode_key(opencode_db, opencode_id)
        if val:
            return val
    return ""


def valid_base_url(url: str, allow_local_http: bool) -> bool:
    parsed = urlparse(url)
    if parsed.scheme == "https" and bool(parsed.netloc):
        return True
    if allow_local_http and parsed.scheme == "http" and parsed.hostname in {"127.0.0.1", "localhost"}:
        return True
    return False


def make_async_client(llm_cfg: dict, timeout: float) -> httpx.AsyncClient:
    t = httpx.Timeout(connect=15.0, read=45.0, write=15.0, pool=15.0)
    has_env_proxy = any(
        os.environ.get(k, "").strip()
        for k in ("https_proxy", "HTTPS_PROXY", "http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY")
    )
    if has_env_proxy:
        return httpx.AsyncClient(timeout=t)
    fallback_proxy = str(llm_cfg.get("proxy", "") or "").strip()
    if fallback_proxy:
        return httpx.AsyncClient(proxy=fallback_proxy, trust_env=False, timeout=t)
    return httpx.AsyncClient(timeout=t)


def parse_json_object(raw: str) -> dict | None:
    text = raw.strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except ValueError:
        m = _FENCE_RE.match(text)
        if m:
            try:
                parsed = json.loads(m.group(1).strip())
                return parsed if isinstance(parsed, dict) else None
            except ValueError:
                pass
        if text.startswith(('"ok",', '"insufficient_context",', '"failed",')):
            try:
                parsed = json.loads('{"status":' + text)
                return parsed if isinstance(parsed, dict) else None
            except ValueError:
                pass
        return None


def extract_usage(obj: dict) -> dict[str, int]:
    raw_usage = obj.get("usage") or {}
    if not isinstance(raw_usage, dict):
        return {}
    out: dict[str, int] = {}
    for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
        v = raw_usage.get(k)
        if isinstance(v, int) and not isinstance(v, bool):
            out[k] = v
    details = raw_usage.get("completion_tokens_details")
    if isinstance(details, dict):
        rt = details.get("reasoning_tokens")
        if isinstance(rt, int) and not isinstance(rt, bool):
            out["reasoning_tokens"] = rt
    return out


async def chat_json_detailed(
    client: httpx.AsyncClient,
    url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    effort: str,
    max_tokens: int,
    timeout: float = 120.0,
) -> tuple[dict | None, dict[str, int], str | None, dict]:
    t0 = time.monotonic()
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "reasoning_effort": effort,
        "max_tokens": int(max_tokens),
        "response_format": {"type": "json_object"},
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    meta: dict = {
        "ttfb_ms": None,
        "first_reasoning_ms": None,
        "first_content_ms": None,
        "elapsed_ms": 0,
        "tok_per_s": 0.0,
        "finish_reason": None,
        "reasoning_text": "",
        "raw_content": "",
    }

    content_parts: list[str] = []
    reasoning_parts: list[str] = []

    async def _stream_once() -> tuple[dict | None, dict[str, int], str | None, dict]:
        async with client.stream("POST", url, json=body, headers=headers) as res:
            meta["ttfb_ms"] = round((time.monotonic() - t0) * 1000)
            if res.status_code >= 400:
                meta["elapsed_ms"] = round((time.monotonic() - t0) * 1000)
                return None, {}, f"http_{res.status_code}", meta
            content_type = res.headers.get("content-type", "").lower()
            if "application/json" in content_type:
                raw_bytes = await res.aread()
                meta["elapsed_ms"] = round((time.monotonic() - t0) * 1000)
                obj = json.loads(raw_bytes)
                choice = obj["choices"][0]
                usage = extract_usage(obj)
                finish_reason = choice.get("finish_reason")
                meta["finish_reason"] = finish_reason
                msg = choice.get("message") or {}
                rc = msg.get("reasoning_content") or ""
                if isinstance(rc, str) and rc:
                    reasoning_parts.append(rc[:24000])
                content = msg.get("content") or ""
                if isinstance(content, str) and content:
                    content_parts.append(content[:24000])
                comp_toks = usage.get("completion_tokens", 0)
                if meta["elapsed_ms"] > 0 and comp_toks > 0:
                    meta["tok_per_s"] = round(comp_toks / (meta["elapsed_ms"] / 1000.0), 1)
                if finish_reason != "stop":
                    return None, usage, f"incomplete_{finish_reason or 'unknown'}", meta
                if not isinstance(content, str) or not content.strip():
                    return None, usage, "empty_content", meta
                parsed = parse_json_object(content)
                if parsed is None:
                    return None, usage, "invalid_json", meta
                return parsed, usage, None, meta

            reasoning_len = 0
            finish_reason = None
            usage: dict[str, int] = {}
            async for raw_line in res.aiter_lines():
                line = raw_line.strip()
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except ValueError:
                    continue
                if obj.get("usage"):
                    usage = extract_usage(obj)
                choices = obj.get("choices") or []
                if choices:
                    ch = choices[0]
                    if ch.get("finish_reason"):
                        finish_reason = ch["finish_reason"]
                    delta = ch.get("delta") or {}
                    rc = delta.get("reasoning_content")
                    if isinstance(rc, str) and rc:
                        if meta["first_reasoning_ms"] is None:
                            meta["first_reasoning_ms"] = round((time.monotonic() - t0) * 1000)
                        if reasoning_len < 24000:
                            take = rc[: 24000 - reasoning_len]
                            reasoning_parts.append(take)
                            reasoning_len += len(take)
                    cc = delta.get("content")
                    if isinstance(cc, str) and cc:
                        if meta["first_content_ms"] is None:
                            meta["first_content_ms"] = round((time.monotonic() - t0) * 1000)
                        content_parts.append(cc)

            meta["elapsed_ms"] = round((time.monotonic() - t0) * 1000)
            meta["finish_reason"] = finish_reason
            content = "".join(content_parts)
            comp_toks = usage.get("completion_tokens", 0)
            if meta["elapsed_ms"] > 0 and comp_toks > 0:
                meta["tok_per_s"] = round(comp_toks / (meta["elapsed_ms"] / 1000.0), 1)
            if finish_reason is not None and finish_reason != "stop":
                return None, usage, f"incomplete_{finish_reason}", meta
            if not content.strip():
                return None, usage, "empty_content", meta
            parsed = parse_json_object(content)
            if parsed is None:
                return None, usage, "invalid_json", meta
            return parsed, usage, None, meta

    try:
        return await asyncio.wait_for(_stream_once(), timeout=float(timeout))
    except (asyncio.TimeoutError, httpx.TimeoutException):
        meta["elapsed_ms"] = round((time.monotonic() - t0) * 1000)
        return None, {}, "timeout", meta
    except httpx.HTTPError:
        meta["elapsed_ms"] = round((time.monotonic() - t0) * 1000)
        return None, {}, "http_error", meta
    except (ImportError, OSError, ValueError, KeyError, IndexError, TypeError):
        meta["elapsed_ms"] = round((time.monotonic() - t0) * 1000)
        return None, {}, "client_error", meta
    finally:
        if reasoning_parts:
            meta["reasoning_text"] = "".join(reasoning_parts)[:24000]
        if content_parts:
            meta["raw_content"] = "".join(content_parts)[:24000]


async def chat_json(
    client: httpx.AsyncClient,
    url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    effort: str,
    max_tokens: int,
    timeout: float = 120.0,
) -> tuple[dict | None, dict[str, int], str | None]:
    parsed, usage, err, _ = await chat_json_detailed(
        client=client,
        url=url,
        api_key=api_key,
        model=model,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        effort=effort,
        max_tokens=max_tokens,
        timeout=timeout,
    )
    return parsed, usage, err


async def chat_tools_detailed(
    client: httpx.AsyncClient,
    url: str,
    api_key: str,
    model: str,
    messages: list[dict],
    tools: list[dict] | None,
    effort: str,
    max_tokens: int,
    timeout: float = 120.0,
) -> tuple[dict | None, dict[str, int], str | None, dict]:
    t0 = time.monotonic()
    body: dict = {
        "model": model,
        "messages": messages,
        "reasoning_effort": effort,
        "max_tokens": int(max_tokens),
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    meta: dict = {
        "ttfb_ms": None,
        "first_reasoning_ms": None,
        "first_content_ms": None,
        "elapsed_ms": 0,
        "tok_per_s": 0.0,
        "finish_reason": None,
        "reasoning_text": "",
        "raw_content": "",
    }
    content_parts: list[str] = []
    reasoning_parts: list[str] = []

    async def _stream_once() -> tuple[dict | None, dict[str, int], str | None, dict]:
        async with client.stream("POST", url, json=body, headers=headers) as res:
            meta["ttfb_ms"] = round((time.monotonic() - t0) * 1000)
            if res.status_code >= 400:
                err_body = (await res.aread()).decode("utf-8", errors="replace").strip()[:300]
                meta["elapsed_ms"] = round((time.monotonic() - t0) * 1000)
                meta["error_detail"] = err_body
                return None, {}, f"http_{res.status_code}", meta
            content_type = res.headers.get("content-type", "").lower()
            if "application/json" in content_type:
                raw_bytes = await res.aread()
                meta["elapsed_ms"] = round((time.monotonic() - t0) * 1000)
                obj = json.loads(raw_bytes)
                choice = obj["choices"][0]
                usage = extract_usage(obj)
                finish_reason = choice.get("finish_reason")
                meta["finish_reason"] = finish_reason
                msg = choice.get("message") or {}
                rc = msg.get("reasoning_content") or ""
                if isinstance(rc, str) and rc:
                    reasoning_parts.append(rc[:24000])
                content = msg.get("content") or ""
                if isinstance(content, str) and content:
                    content_parts.append(content[:24000])
                tool_calls = msg.get("tool_calls") or []
                comp_toks = usage.get("completion_tokens", 0)
                if meta["elapsed_ms"] > 0 and comp_toks > 0:
                    meta["tok_per_s"] = round(comp_toks / (meta["elapsed_ms"] / 1000.0), 1)
                if finish_reason not in (None, "stop", "tool_calls"):
                    return None, usage, f"incomplete_{finish_reason}", meta
                if not str(content).strip() and not tool_calls:
                    return None, usage, "empty_response", meta
                assistant_msg: dict = {"role": "assistant", "content": content}
                if tool_calls:
                    assistant_msg["tool_calls"] = tool_calls
                if rc:
                    assistant_msg["reasoning_content"] = rc[:24000]
                return assistant_msg, usage, None, meta

            reasoning_len = 0
            finish_reason = None
            usage: dict[str, int] = {}
            tc_map: dict[int, dict] = {}
            async for raw_line in res.aiter_lines():
                line = raw_line.strip()
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except ValueError:
                    continue
                if obj.get("usage"):
                    usage = extract_usage(obj)
                choices = obj.get("choices") or []
                if choices:
                    ch = choices[0]
                    if ch.get("finish_reason"):
                        finish_reason = ch["finish_reason"]
                    delta = ch.get("delta") or {}
                    rc = delta.get("reasoning_content")
                    if isinstance(rc, str) and rc:
                        if meta["first_reasoning_ms"] is None:
                            meta["first_reasoning_ms"] = round((time.monotonic() - t0) * 1000)
                        if reasoning_len < 24000:
                            take = rc[: 24000 - reasoning_len]
                            reasoning_parts.append(take)
                            reasoning_len += len(take)
                    cc = delta.get("content")
                    if isinstance(cc, str) and cc:
                        if meta["first_content_ms"] is None:
                            meta["first_content_ms"] = round((time.monotonic() - t0) * 1000)
                        content_parts.append(cc)
                    tcs = delta.get("tool_calls") or []
                    if isinstance(tcs, list):
                        for tc in tcs:
                            if not isinstance(tc, dict):
                                continue
                            idx = tc.get("index", 0)
                            if not isinstance(idx, int):
                                idx = 0
                            slot = tc_map.setdefault(
                                idx,
                                {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                            )
                            if tc.get("id"):
                                slot["id"] = str(tc["id"])
                            if tc.get("type"):
                                slot["type"] = str(tc["type"])
                            fn = tc.get("function") or {}
                            if isinstance(fn, dict):
                                if fn.get("name"):
                                    slot["function"]["name"] += str(fn["name"])
                                if fn.get("arguments"):
                                    slot["function"]["arguments"] += str(fn["arguments"])

            meta["elapsed_ms"] = round((time.monotonic() - t0) * 1000)
            meta["finish_reason"] = finish_reason
            content = "".join(content_parts)
            tool_calls = [tc_map[i] for i in sorted(tc_map)]
            comp_toks = usage.get("completion_tokens", 0)
            if meta["elapsed_ms"] > 0 and comp_toks > 0:
                meta["tok_per_s"] = round(comp_toks / (meta["elapsed_ms"] / 1000.0), 1)
            if finish_reason not in (None, "stop", "tool_calls"):
                return None, usage, f"incomplete_{finish_reason}", meta
            if not content.strip() and not tool_calls:
                return None, usage, "empty_response", meta
            assistant_msg = {"role": "assistant", "content": content}
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            if reasoning_parts:
                assistant_msg["reasoning_content"] = "".join(reasoning_parts)[:24000]
            return assistant_msg, usage, None, meta

    try:
        return await asyncio.wait_for(_stream_once(), timeout=float(timeout))
    except (asyncio.TimeoutError, httpx.TimeoutException):
        meta["elapsed_ms"] = round((time.monotonic() - t0) * 1000)
        return None, {}, "timeout", meta
    except httpx.HTTPError:
        meta["elapsed_ms"] = round((time.monotonic() - t0) * 1000)
        return None, {}, "http_error", meta
    except (ImportError, OSError, ValueError, KeyError, IndexError, TypeError):
        meta["elapsed_ms"] = round((time.monotonic() - t0) * 1000)
        return None, {}, "client_error", meta
    finally:
        if reasoning_parts:
            meta["reasoning_text"] = "".join(reasoning_parts)[:24000]
        if content_parts:
            meta["raw_content"] = "".join(content_parts)[:24000]


def _build_chunks(items: list[dict], chunk_chars: int) -> list[str]:
    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0
    for item in items:
        text = item.get("content", "")
        if not text:
            continue
        header = f"=== FILE: {item.get('path', '')} ==="
        block = f"{header}\n{text}"
        if len(block) <= chunk_chars:
            if current_len + len(block) + 2 > chunk_chars and current_parts:
                chunks.append("\n\n".join(current_parts))
                current_parts = [block]
                current_len = len(block)
            else:
                current_parts.append(block)
                current_len += len(block) + 2
        else:
            if current_parts:
                chunks.append("\n\n".join(current_parts))
                current_parts = []
                current_len = 0
            lines = text.splitlines()
            part_lines: list[str] = []
            part_len = len(header) + 1
            for line in lines:
                if part_len + len(line) + 1 > chunk_chars and part_lines:
                    chunks.append(header + "\n" + "\n".join(part_lines))
                    part_lines = [line]
                    part_len = len(header) + 1 + len(line) + 1
                else:
                    part_lines.append(line)
                    part_len += len(line) + 1
            if part_lines:
                chunks.append(header + "\n" + "\n".join(part_lines))
    if current_parts:
        chunks.append("\n\n".join(current_parts))
    return chunks


async def reduce_items(items: list[dict], query: str, config: dict) -> tuple[dict | None, str]:
    llm_cfg = config.get("llm", {})
    if not llm_cfg.get("enabled", True):
        return None, "llm_disabled"
    api_key = resolve_api_key(llm_cfg)
    if not api_key:
        return None, "unconfigured"
    base_url = str(llm_cfg.get("base_url", "https://api.deepseek.com")).rstrip("/")
    if not valid_base_url(base_url, bool(llm_cfg.get("allow_local_http", False))):
        return None, "invalid_base_url"
    chunks = _build_chunks(items, int(llm_cfg.get("chunk_chars", 24000)))
    model = str(llm_cfg.get("model", "deepseek-flash"))
    effort = str(llm_cfg.get("worker_effort") or llm_cfg.get("reasoning_effort", "max"))
    max_tokens = int(llm_cfg.get("worker_max_tokens") or llm_cfg.get("max_tokens", 16384))
    if not chunks:
        return {
            "model": model,
            "effort": effort,
            "findings": [],
            "chunks_total": 0,
            "chunks_succeeded": 0,
            "usage": {},
        }, "ok"

    url = f"{base_url}/chat/completions"
    sem = asyncio.Semaphore(max(1, int(llm_cfg.get("max_concurrency", 6))))
    timeout = float(llm_cfg.get("timeout_seconds", 120))
    total_timeout = float(llm_cfg.get("total_timeout_seconds", 180))

    async def process_chunk(client: httpx.AsyncClient, chunk: str) -> tuple[list[dict], dict[str, int], str | None, dict]:
        async with sem:
            parsed, usage, err, meta = await chat_json_detailed(
                client=client,
                url=url,
                api_key=api_key,
                model=model,
                system_prompt=REDUCER_SYSTEM_PROMPT,
                user_prompt=f"Query: {query}\n\nExcerpts:\n{chunk}",
                effort=effort,
                max_tokens=max_tokens,
                timeout=timeout,
            )
        if err is not None or parsed is None:
            return [], usage, err or "invalid_json", meta
        if not parsed.get("relevant"):
            return [], usage, None, meta
        hits = parsed.get("hits") or []
        if not isinstance(hits, list):
            return [], usage, "invalid_hits", meta
        clean_hits = []
        for h in hits:
            if isinstance(h, dict):
                clean_hits.append(
                    {
                        "file": str(h.get("file", "")),
                        "lines": str(h.get("lines", "")),
                        "evidence": str(h.get("evidence", "")),
                    }
                )
        return clean_hits, usage, None, meta

    async def run_all():
        async with make_async_client(llm_cfg, timeout) as client:
            return await asyncio.gather(*(process_chunk(client, c) for c in chunks))

    try:
        results = await asyncio.wait_for(run_all(), timeout=total_timeout)
    except asyncio.TimeoutError:
        return None, "total_timeout"

    findings: list[dict] = []
    usage_totals: dict[str, int] = {}
    succeeded = 0
    errors: list[str] = []
    ttfb_vals: list[int] = []
    fc_vals: list[int] = []
    el_vals: list[int] = []
    tps_vals: list[float] = []
    chunk_reasoning: list[str] = []
    for hits, usage, err, meta in results:
        if err is None:
            succeeded += 1
            findings.extend(hits)
        else:
            errors.append(err)
        for k in ("prompt_tokens", "completion_tokens", "total_tokens", "reasoning_tokens"):
            v = usage.get(k)
            if isinstance(v, int) and not isinstance(v, bool):
                usage_totals[k] = usage_totals.get(k, 0) + v
        if isinstance(meta.get("ttfb_ms"), int):
            ttfb_vals.append(meta["ttfb_ms"])
        if isinstance(meta.get("first_content_ms"), int):
            fc_vals.append(meta["first_content_ms"])
        if isinstance(meta.get("elapsed_ms"), int) and meta["elapsed_ms"] > 0:
            el_vals.append(meta["elapsed_ms"])
        if isinstance(meta.get("tok_per_s"), (int, float)) and meta["tok_per_s"] > 0:
            tps_vals.append(float(meta["tok_per_s"]))
        if meta.get("reasoning_text") and len(chunk_reasoning) < 4:
            chunk_reasoning.append(meta["reasoning_text"][:4000])

    if succeeded == 0:
        return None, errors[0] if errors else "reducer_failed"

    timings = {
        "ttfb_ms": max(ttfb_vals) if ttfb_vals else None,
        "first_content_ms": max(fc_vals) if fc_vals else None,
        "elapsed_ms": max(el_vals) if el_vals else None,
        "tok_per_s": round(sum(tps_vals) / len(tps_vals), 1) if tps_vals else 0.0,
    }

    return {
        "model": model,
        "effort": effort,
        "findings": findings,
        "chunks_total": len(chunks),
        "chunks_succeeded": succeeded,
        "usage": usage_totals,
        "timings": timings,
        "chunk_reasoning": chunk_reasoning,
    }, "ok"
