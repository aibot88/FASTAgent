import json
import os
import re
import tempfile
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from fastagent.config import ROOT

_LOCK = threading.Lock()
_REQ_ID_RE = re.compile(r"^[a-f0-9]{6,32}$")
ALLOWED_FEEDBACK_LABELS = {
    "win",
    "rule_wrong",
    "route_wrong",
    "missing_context",
    "quality_gap",
    "edit_error",
    "redundant_turns",
}


def _derive_stage(ev: dict) -> str:
    if ev.get("stage"):
        return str(ev["stage"])
    if ev.get("tool") != "fast_solve":
        return "local_io" if ev.get("route") == "local" else "reduced"
    if ev.get("decision") == "rule_skip":
        return "rule_skip"
    if ev.get("route") == "deepseek" and ev.get("status") in {"ok", "partial"}:
        return "agent_ok"
    if ev.get("status") == "local_required" and (not ev.get("error") or ev.get("error") == "low_confidence"):
        return "decision_reject"
    return "agent_err"


def new_request_id() -> str:
    return uuid.uuid4().hex[:8]


def _logs_dir(config: dict) -> Path:
    t_cfg = config.get("telemetry", {})
    raw = str(t_cfg.get("logs_dir", "logs") or "logs").strip()
    p = Path(raw).expanduser()
    return p if p.is_absolute() else (ROOT / p)


def _atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        f.write(content)
        tmp = Path(f.name)
    try:
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _append_jsonl(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(data, ensure_ascii=False) + "\n"
    with _LOCK:
        fd = os.open(path, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as f:
            f.write(line)


def _prune_traces(traces_dir: Path, max_traces: int) -> None:
    if max_traces < 1 or not traces_dir.is_dir():
        return
    files = sorted(
        (p for p in traces_dir.iterdir() if p.is_file() and p.suffix == ".json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for old in files[max_traces:]:
        old.unlink(missing_ok=True)


def record_run(config: dict, event: dict, trace: dict | None = None) -> None:
    t_cfg = config.get("telemetry", {})
    if not t_cfg.get("enabled", True):
        return
    try:
        base = _logs_dir(config)
        ts = datetime.now(timezone.utc).isoformat()
        full_event = {"ts": ts, **event}
        _append_jsonl(base / "events.jsonl", full_event)
        if trace is not None and t_cfg.get("debug_trace", True):
            req_id = str(full_event.get("request_id", ""))
            if _REQ_ID_RE.match(req_id):
                traces_dir = base / "traces"
                trace_doc = {
                    "request_id": req_id,
                    "ts": ts,
                    "event": full_event,
                    **trace,
                }
                _atomic_write_json(traces_dir / f"{req_id}.json", trace_doc)
                _prune_traces(traces_dir, int(t_cfg.get("max_traces", 80)))
    except OSError:
        pass


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows: list[dict] = []
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    rows.append(obj)
            except ValueError:
                continue
    except OSError:
        return []
    return rows


def _read_comparisons_map(base: Path) -> dict[str, list[dict]]:
    comp_dir = base / "comparisons"
    out: dict[str, list[dict]] = {}
    if not comp_dir.is_dir():
        return out
    for p in sorted(comp_dir.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            obj = json.loads(p.read_text(encoding="utf-8", errors="replace"))
            if isinstance(obj, dict) and obj.get("request_id"):
                out.setdefault(str(obj["request_id"]), []).append(obj)
        except (OSError, ValueError):
            continue
    return out


def _percentile(sorted_vals: list[int], pct: float) -> int | None:
    if not sorted_vals:
        return None
    idx = min(len(sorted_vals) - 1, max(0, round((len(sorted_vals) - 1) * pct)))
    return sorted_vals[idx]


def list_runs(
    config: dict,
    limit: int = 50,
    tool_filter: str = "",
    status_filter: str = "",
    llm_only: bool = False,
    stage_filter: str = "",
    deepseek_only: bool = False,
) -> dict:
    base = _logs_dir(config)
    events = _read_jsonl(base / "events.jsonl")
    feedback_rows = _read_jsonl(base / "feedback.jsonl")
    latest_fb: dict[str, dict] = {}
    for row in feedback_rows:
        rid = str(row.get("request_id", ""))
        if rid:
            latest_fb[rid] = row
    comp_map = _read_comparisons_map(base)

    all_events = list(reversed(events))
    if deepseek_only:
        scoped_events = [ev for ev in all_events if ev.get("route") == "deepseek"]
    elif llm_only:
        scoped_events = [
            ev
            for ev in all_events
            if ev.get("tool") == "fast_solve" or ev.get("route") == "deepseek"
        ]
    else:
        scoped_events = all_events
    scoped_rids = {str(ev.get("request_id", "")) for ev in scoped_events}

    by_tool: dict[str, int] = {}
    fs_total = 0
    fs_sweet = 0
    fs_rule_skipped = 0
    fs_dec_rejected = 0
    fs_agent_err = 0
    local_req = 0

    for ev in all_events:
        tool = str(ev.get("tool", "unknown"))
        st = str(ev.get("status", ""))
        stage = _derive_stage(ev)
        if st == "local_required":
            local_req += 1
        if tool == "fast_solve":
            fs_total += 1
            if stage == "rule_skip":
                fs_rule_skipped += 1
            elif stage == "decision_reject":
                fs_dec_rejected += 1
            elif stage == "agent_ok":
                fs_sweet += 1
            elif stage == "agent_err":
                fs_agent_err += 1

    write_runs = 0
    latencies: list[int] = []
    reason_tokens: list[int] = []
    speeds: list[float] = []
    turn_vals: list[int] = []
    fb_counts: dict[str, int] = {}

    for ev in scoped_events:
        tool = str(ev.get("tool", "unknown"))
        by_tool[tool] = by_tool.get(tool, 0) + 1
        stage = _derive_stage(ev)
        if (ev.get("files_modified_count") or 0) > 0:
            write_runs += 1
        turns = ev.get("turns")
        if isinstance(turns, int) and turns > 0:
            turn_vals.append(turns)
        ms = ev.get("total_ms")
        if isinstance(ms, int) and ms >= 0 and (not (llm_only or deepseek_only) or stage != "rule_skip"):
            latencies.append(ms)
        rt = ev.get("reasoning_tokens")
        if isinstance(rt, int) and rt > 0:
            reason_tokens.append(rt)
        tps = ev.get("tok_per_s")
        if isinstance(tps, (int, float)) and tps > 0:
            speeds.append(float(tps))

    for rid, fb in latest_fb.items():
        if rid not in scoped_rids:
            continue
        lbl = str(fb.get("label", ""))
        if lbl:
            fb_counts[lbl] = fb_counts.get(lbl, 0) + 1

    filtered: list[dict] = []
    tf = tool_filter.strip()
    sf = status_filter.strip()
    stf = stage_filter.strip()
    cap = max(1, min(int(limit), 200))
    source_events = (
        all_events
        if stf in {"rule_skip", "decision_reject", "agent_err", "local_io"}
        else scoped_events
    )
    for ev in source_events:
        stage = _derive_stage(ev)
        if tf and ev.get("tool") != tf:
            continue
        if sf and ev.get("status") != sf:
            continue
        if stf == "write_runs":
            if (ev.get("files_modified_count") or 0) <= 0:
                continue
        elif stf == "read_runs":
            if (ev.get("files_modified_count") or 0) > 0:
                continue
        elif stf and stage != stf:
            continue
        rid = str(ev.get("request_id", ""))
        enriched = dict(ev)
        enriched["stage"] = stage
        enriched["task_preview"] = str(ev.get("task_preview") or "")
        fb = latest_fb.get(rid)
        enriched["feedback_label"] = fb.get("label", "") if fb else ""
        enriched["feedback_note"] = fb.get("note", "") if fb else ""
        enriched["comparison_count"] = len(comp_map.get(rid, []))
        filtered.append(enriched)
        if len(filtered) >= cap:
            break

    fs_decided = max(0, fs_total - fs_rule_skipped)
    fb_total = sum(fb_counts.values())
    win_count = fb_counts.get("win", 0)
    sorted_lat = sorted(latencies)
    kpis = {
        "total_runs": len(all_events),
        "visible_runs": len(scoped_events),
        "by_tool": by_tool,
        "fast_solve_total": fs_total,
        "rule_skipped_count": fs_rule_skipped,
        "decision_rejected_count": fs_dec_rejected,
        "agent_error_count": fs_agent_err,
        "sweet_spot_hits": fs_sweet,
        "sweet_spot_rate": round((fs_sweet / fs_decided) * 100, 1) if fs_decided else (round((fs_sweet / fs_total) * 100, 1) if fs_total else None),
        "write_runs_count": write_runs,
        "avg_turns": round(sum(turn_vals) / len(turn_vals), 1) if turn_vals else None,
        "local_required_count": local_req,
        "p50_ms": _percentile(sorted_lat, 0.50),
        "p95_ms": _percentile(sorted_lat, 0.95),
        "avg_reasoning_tokens": round(sum(reason_tokens) / len(reason_tokens)) if reason_tokens else None,
        "avg_tok_per_s": round(sum(speeds) / len(speeds), 1) if speeds else None,
        "feedback_counts": fb_counts,
        "win_rate": round((win_count / fb_total) * 100, 1) if fb_total else None,
        "comparisons_count": sum(len(v) for v in comp_map.values()),
    }
    return {"kpis": kpis, "runs": filtered}


def get_trace(config: dict, request_id: str) -> dict:
    rid = str(request_id or "").strip()
    if not _REQ_ID_RE.match(rid):
        return {"error": "invalid_request_id"}
    base = _logs_dir(config)
    trace_path = base / "traces" / f"{rid}.json"
    if not trace_path.exists():
        events = [e for e in _read_jsonl(base / "events.jsonl") if e.get("request_id") == rid]
        if not events:
            return {"error": "trace_not_found", "request_id": rid}
        doc = {"request_id": rid, "event": events[-1], "trace_missing": True}
    else:
        try:
            doc = json.loads(trace_path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError):
            return {"error": "trace_read_error", "request_id": rid}

    fb_rows = [r for r in _read_jsonl(base / "feedback.jsonl") if r.get("request_id") == rid]
    if fb_rows:
        doc["feedback"] = fb_rows[-1]
    comp_map = _read_comparisons_map(base)
    doc["comparisons"] = comp_map.get(rid, [])
    return doc


def save_feedback(config: dict, request_id: str, label: str, note: str = "") -> dict:
    rid = str(request_id or "").strip()
    if not _REQ_ID_RE.match(rid):
        return {"error": "invalid_request_id"}
    lbl = str(label or "").strip()
    if lbl not in ALLOWED_FEEDBACK_LABELS:
        return {"error": "invalid_feedback_label"}
    base = _logs_dir(config)
    entry = {
        "request_id": rid,
        "label": lbl,
        "note": str(note or "")[:500],
        "ts": datetime.now(timezone.utc).isoformat(),
    }
    _append_jsonl(base / "feedback.jsonl", entry)
    trace_path = base / "traces" / f"{rid}.json"
    if trace_path.exists():
        try:
            doc = json.loads(trace_path.read_text(encoding="utf-8", errors="replace"))
            doc["feedback"] = entry
            _atomic_write_json(trace_path, doc)
        except (OSError, ValueError):
            pass
    return {"status": "ok", "feedback": entry}


def save_comparison(config: dict, comparison: dict) -> dict:
    base = _logs_dir(config)
    cmp_id = str(comparison.get("cmp_id") or uuid.uuid4().hex[:8])
    comparison["cmp_id"] = cmp_id
    comp_path = base / "comparisons" / f"{cmp_id}.json"
    _atomic_write_json(comp_path, comparison)
    rid = str(comparison.get("request_id", ""))
    if _REQ_ID_RE.match(rid):
        trace_path = base / "traces" / f"{rid}.json"
        if trace_path.exists():
            try:
                doc = json.loads(trace_path.read_text(encoding="utf-8", errors="replace"))
                ids = doc.setdefault("comparison_ids", [])
                if cmp_id not in ids:
                    ids.append(cmp_id)
                _atomic_write_json(trace_path, doc)
            except (OSError, ValueError):
                pass
    return comparison
