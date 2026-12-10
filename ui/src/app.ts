import {
  App,
  applyDocumentTheme,
  applyHostStyleVariables,
} from "@modelcontextprotocol/ext-apps";

type RunEvent = {
  request_id: string;
  ts?: string;
  tool: string;
  stage?: string;
  task_preview?: string;
  route?: string;
  mode?: string;
  status: string;
  model?: string;
  decision?: string;
  confidence?: number;
  reason?: string;
  decision_effort?: string;
  worker_effort?: string;
  total_ms?: number;
  local_io_ms?: number;
  decision_ms?: number;
  worker_ms?: number;
  worker_ttfb_ms?: number;
  worker_first_content_ms?: number;
  tok_per_s?: number;
  total_input_bytes?: number;
  files_requested?: number;
  files_read?: number;
  turns?: number;
  tool_calls_count?: number;
  files_modified_count?: number;
  allow_write?: boolean;
  reasoning_tokens?: number;
  completion_tokens?: number;
  prompt_tokens?: number;
  error?: string | null;
  feedback_label?: string;
  feedback_note?: string;
  comparison_count?: number;
};

type Kpis = {
  total_runs: number;
  visible_runs?: number;
  by_tool: Record<string, number>;
  fast_solve_total: number;
  rule_skipped_count?: number;
  decision_rejected_count?: number;
  agent_error_count?: number;
  sweet_spot_hits: number;
  sweet_spot_rate: number | null;
  write_runs_count?: number;
  avg_turns?: number | null;
  local_required_count: number;
  p50_ms: number | null;
  p95_ms: number | null;
  avg_reasoning_tokens: number | null;
  avg_tok_per_s: number | null;
  feedback_counts: Record<string, number>;
  win_rate?: number | null;
  comparisons_count: number;
};

type Comparison = {
  cmp_id: string;
  request_id: string;
  ts: string;
  baseline_model: string;
  status: string;
  neon_elapsed_ms: number;
  fast_elapsed_ms: number;
  elapsed_diff_ms: number;
  speedup_ratio: number | null;
  neon_num_turns: number;
  neon_usage?: Record<string, number>;
  fast_usage?: {
    decision?: Record<string, number>;
    worker?: Record<string, number>;
  };
  neon_response: string;
  fast_response: string;
  fast_diffs?: string;
  compare_mode?: string;
  neon_tool_calls_count?: number;
  neon_tool_calls?: Array<{ tool: string; status: string; duration_ms?: number; summary?: string }>;
  used_pre_edit_snapshot?: boolean;
  files_compared?: string[];
};

type CompareJob = {
  cmp_id: string;
  request_id: string;
  baseline_model: string;
  status: string;
  phase?: string;
  elapsed_ms?: number;
  chars_received?: number;
  step_count?: number;
  tool_calls_count?: number;
  last_tool?: string;
  error?: string;
  detail?: string;
  comparison?: Comparison | null;
};

type TraceDoc = {
  request_id: string;
  ts?: string;
  event?: RunEvent;
  task?: string;
  query?: string;
  context_preview?: string;
  file_specs?: unknown[];
  files_resolved?: string[];
  file_errors?: Array<{ path: string; status: string }>;
  decision_reasoning?: string;
  worker_reasoning?: string;
  chunk_reasoning?: string[];
  answer?: string;
  findings?: Array<{ file: string; lines: string; evidence: string }>;
  citations?: string[];
  caveats?: string;
  feedback?: { label: string; note: string; ts: string };
  comparisons?: Comparison[];
  active_compare?: CompareJob | null;
  error?: string;
  cwd?: string;
  allow_write?: boolean;
  rule_reason?: string;
  turn_reasoning?: Array<{ turn: number; reasoning: string }>;
  turns_detail?: Array<{
    turn: number;
    llm_ms: number;
    ttfb_ms?: number | null;
    first_content_ms?: number | null;
    tok_per_s?: number;
    prompt_tokens?: number;
    completion_tokens?: number;
    reasoning_tokens?: number;
    finish_reason?: string | null;
    tool_io_ms?: number;
    tool_names?: string[];
  }>;
  agent_steps?: Array<{
    turn: number;
    tool: string;
    args?: Record<string, unknown>;
    status: string;
    elapsed_ms?: number;
    summary?: string;
    output_preview?: string;
    diff?: string;
  }>;
  files_modified?: Array<{ path: string; rel_path: string; action: string; created?: boolean; diff?: string }>;
  files_before?: Record<string, { existed?: boolean; rel_path?: string; content?: string; truncated?: boolean }>;
  root?: string;
  glob?: string;
  patterns?: string[];
  matches?: Array<{ pattern: string; status: string; bytes: number; match_lines?: number; preview?: string }>;
  total_matching_files?: number;
  returned_files?: number;
  truncated?: boolean;
  repo_files?: Array<{ path: string; bytes: number; symbols?: string[] }>;
};

const state = {
  kpis: null as Kpis | null,
  runs: [] as RunEvent[],
  selectedId: "",
  trace: null as TraceDoc | null,
  activeTab: "result" as "result" | "reasoning" | "compare",
  autoRefresh: true,
  deepseekOnly: true,
  stageFilter: "",
  baselineModel: "gemini-4-neon-xhigh",
  comparing: false,
  activeCompare: null as CompareJob | null,
  compareError: "",
  feedbackStatus: "",
  canSendMessage: false,
  lastPollError: "",
};

let comparePollTimer: ReturnType<typeof setInterval> | null = null;

const app = new App({ name: "FASTAgent Monitor", version: "1.0.0" }, {});

function esc(v: unknown): string {
  return String(v ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function fmtMs(ms: number | null | undefined): string {
  if (ms === null || ms === undefined || Number.isNaN(ms)) return "—";
  if (ms >= 1000) return `${(ms / 1000).toFixed(1)}s`;
  return `${ms}ms`;
}

function fmtTime(ts?: string): string {
  if (!ts) return "";
  const d = new Date(ts);
  if (Number.isNaN(d.getTime())) return ts.slice(11, 19);
  return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

function extractPayload(res: any): any {
  if (!res) return null;
  if (res.structuredContent && typeof res.structuredContent === "object") {
    return res.structuredContent;
  }
  const txt = res.content?.[0]?.text;
  if (typeof txt === "string") {
    try {
      return JSON.parse(txt);
    } catch {
      return null;
    }
  }
  return null;
}

function fbIcon(label?: string): string {
  if (label === "win") return "👍 胜出";
  if (label === "rule_wrong") return "👎 规则误判";
  if (label === "route_wrong") return "👎 路由误判";
  if (label === "edit_error") return "👎 编辑有误";
  if (label === "redundant_turns") return "👎 轮次冗余";
  if (label === "missing_context") return "👎 缺文件";
  if (label === "quality_gap") return "👎 质量差距";
  return "";
}

function renderDiff(diffText: string): string {
  const lines = String(diffText || "").split("\n");
  return `<pre class="diff-pre">${lines
    .map((line) => {
      if (line.startsWith("+++") || line.startsWith("---")) {
        return `<span class="diff-hdr">${esc(line)}</span>`;
      }
      if (line.startsWith("@@")) {
        return `<span class="diff-hunk">${esc(line)}</span>`;
      }
      if (line.startsWith("+")) {
        return `<span class="diff-add">${esc(line)}</span>`;
      }
      if (line.startsWith("-")) {
        return `<span class="diff-del">${esc(line)}</span>`;
      }
      return `${esc(line)}\n`;
    })
    .join("")}</pre>`;
}

function renderWaterfall(ev: RunEvent): string {
  if (ev.stage === "rule_skip" || ev.decision === "rule_skip") {
    return `<div class="wf" title="Layer 0 Rule Skip 0ms"><span class="wf-rule" style="width:100%"></span></div>`;
  }
  const total = Math.max(1, ev.total_ms || 1);
  const io = Math.max(0, ev.local_io_ms || 0);
  const dec = Math.max(0, ev.decision_ms || 0);
  const wTotal = Math.max(0, ev.worker_ms || 0);
  const pIo = Math.round((io / total) * 100);
  const pDec = Math.round((dec / total) * 100);
  if ((ev.turns || 0) > 1) {
    const pWork = Math.max(0, 100 - pIo - pDec);
    return `
      <div class="wf" title="IO ${io}ms | Dec ${dec}ms | Worker (${ev.turns} turns) ${wTotal}ms">
        ${pIo > 0 ? `<span class="wf-io" style="width:${pIo}%"></span>` : ""}
        ${pDec > 0 ? `<span class="wf-dec" style="width:${pDec}%"></span>` : ""}
        ${pWork > 0 ? `<span class="wf-out" style="width:${pWork}%"></span>` : ""}
      </div>
    `;
  }
  const fc = ev.worker_first_content_ms;
  const wThink = fc && fc > 0 ? Math.min(wTotal, fc) : Math.round(wTotal * 0.7);
  const wOut = Math.max(0, wTotal - wThink);
  const pThink = Math.round((wThink / total) * 100);
  const pOut = Math.max(0, 100 - pIo - pDec - pThink);
  return `
    <div class="wf" title="IO ${io}ms | Dec ${dec}ms | Think ${wThink}ms | Out ${wOut}ms">
      ${pIo > 0 ? `<span class="wf-io" style="width:${pIo}%"></span>` : ""}
      ${pDec > 0 ? `<span class="wf-dec" style="width:${pDec}%"></span>` : ""}
      ${pThink > 0 ? `<span class="wf-think" style="width:${pThink}%"></span>` : ""}
      ${pOut > 0 ? `<span class="wf-out" style="width:${pOut}%"></span>` : ""}
    </div>
  `;
}

function renderKpis(): string {
  const k = state.kpis;
  if (!k) return "";
  const rate = k.sweet_spot_rate !== null ? `${k.sweet_spot_rate}%` : "—";
  const p50 = fmtMs(k.p50_ms);
  const p95 = fmtMs(k.p95_ms);
  const rt = k.avg_reasoning_tokens !== null ? String(k.avg_reasoning_tokens) : "—";
  const tps = k.avg_tok_per_s !== null ? `${k.avg_tok_per_s}` : "—";
  const avgTurns = k.avg_turns !== null && k.avg_turns !== undefined ? `${k.avg_turns}` : "—";
  const winRate = k.win_rate !== null && k.win_rate !== undefined ? `${k.win_rate}%` : "—";
  const fbWin = k.feedback_counts?.win || 0;
  const fbTotal = Object.values(k.feedback_counts || {}).reduce((a, b) => a + b, 0);
  const fbBad = Math.max(0, fbTotal - fbWin);
  return `
    <div class="kpis">
      <div class="kpi"><div class="kpi-l">三层漏斗 (L0/L1/L2)</div><div class="kpi-v">L0 ${k.rule_skipped_count ?? 0} · L1 ${k.decision_rejected_count ?? 0} · L2 ${k.sweet_spot_hits} <span class="muted">(${rate})</span></div></div>
      <div class="kpi"><div class="kpi-l">LLM P50 / P95</div><div class="kpi-v">${p50} / ${p95}</div></div>
      <div class="kpi"><div class="kpi-l">Avg Turns · 写盘</div><div class="kpi-v">${avgTurns} 轮 · ${k.write_runs_count ?? 0} 改</div></div>
      <div class="kpi"><div class="kpi-l">Speed · Think</div><div class="kpi-v">${tps} tok/s <span class="muted">· ${rt}rt</span></div></div>
      <div class="kpi"><div class="kpi-l">质量胜率</div><div class="kpi-v">${winRate} <span class="muted">(👍${fbWin}/👎${fbBad})</span></div></div>
      <div class="kpi"><div class="kpi-l">A/B 对比</div><div class="kpi-v">${k.comparisons_count}</div></div>
    </div>
  `;
}

function renderRunList(): string {
  if (!state.runs.length) {
    return `<div class="empty">${
      state.deepseekOnly
        ? "暂无 DeepSeek 执行记录。命中甜区并由 DeepSeek 处理的任务会自动显示在此处。"
        : "当前筛选下暂无记录。"
    }</div>`;
  }
  return state.runs
    .map((ev) => {
      const sel = ev.request_id === state.selectedId ? "run-row selected" : "run-row";
      const stg = ev.stage || "";
      const routeTag =
        stg === "rule_skip" || ev.decision === "rule_skip"
          ? "🛡 L0 规则跳过"
          : stg === "decision_reject"
            ? "↩ L1 交还 Neon"
            : ev.route === "deepseek"
              ? `⚡ L2 DeepSeek ${ev.worker_effort || "max"}${ev.turns ? ` · ${ev.turns}轮` : ""}${
                  ev.files_modified_count ? ` · 改${ev.files_modified_count}文件` : ""
                }`
              : ev.route === "local"
                ? `📁 本地 IO (${ev.mode || "raw"})`
                : `⚠ ${ev.error || "交还 Neon"}`;
      const stCls =
        ev.status === "ok" || ev.status === "partial"
          ? "badge ok"
          : ev.status === "local_required"
            ? "badge warn"
            : "badge err";
      const fb = fbIcon(ev.feedback_label);
      const cmp = ev.comparison_count ? `<span class="badge info">A/B×${ev.comparison_count}</span>` : "";
      return `
        <div class="${sel}" data-rid="${esc(ev.request_id)}">
          <div class="run-top">
            <span class="mono muted">${esc(fmtTime(ev.ts))}</span>
            <span class="badge tool">${esc(ev.tool)}</span>
            <span class="badge route">${esc(routeTag)}</span>
            <span class="${stCls}">${esc(ev.status)}</span>
            ${cmp}
            ${fb ? `<span class="badge fb">${esc(fb)}</span>` : ""}
            <span class="spacer"></span>
            <span class="mono">${esc(fmtMs(ev.total_ms))}</span>
            ${ev.reasoning_tokens ? `<span class="mono muted">${ev.reasoning_tokens}rt</span>` : ""}
          </div>
          ${ev.task_preview ? `<div class="task-line">${esc(ev.task_preview)}</div>` : ""}
          ${renderWaterfall(ev)}
        </div>
      `;
    })
    .join("");
}

function parseFileLink(cite: string): string {
  const m = cite.match(/^(.*?):L?\d+/);
  return m ? m[1] : cite;
}

function renderTraceResult(t: TraceDoc): string {
  const promptText = t.task || t.query || "(no task/query recorded)";
  const hasPrompt = Boolean((t.task || "").trim() || (t.query || "").trim());
  const scopeRoot = t.cwd || t.root || "";
  const hasScope = Boolean(scopeRoot || (t.patterns && t.patterns.length) || t.glob || t.allow_write !== undefined);
  const files = t.files_resolved || [];
  const errs = t.file_errors || [];
  const cites = t.citations || [];
  const findings = t.findings || [];
  const matches = t.matches || [];
  const repoFiles = t.repo_files || [];
  const modified = t.files_modified || [];
  const steps = t.agent_steps || [];
  const turnsDetail = t.turns_detail || [];
  const ev = t.event;
  const toolName = ev?.tool || "";
  const filesLabel =
    toolName === "batch_grep"
      ? "Matched Files"
      : toolName === "repo_map"
        ? "Mapped Files"
        : "Files Touched";
  const repoMapText = repoFiles
    .map((rf) => {
      const syms = (rf.symbols || []).map((s) => `  ${s}`).join("\n");
      return syms ? `${rf.path} (${rf.bytes} B)\n${syms}` : `${rf.path} (${rf.bytes} B)`;
    })
    .join("\n");
  return `
    ${
      hasPrompt || !hasScope
        ? `<div class="sec"><div class="sec-t">Task / Query</div><pre class="code">${esc(promptText)}</pre></div>`
        : ""
    }
    ${
      hasScope
        ? `<div class="sec">
            <div class="sec-t">Scope</div>
            ${
              scopeRoot
                ? `<div class="mono">${esc(scopeRoot)}${t.glob ? ` · glob: <b>${esc(t.glob)}</b>` : ""}${
                    t.allow_write !== undefined
                      ? ` · <span class="badge ${t.allow_write ? "ok" : "warn"}">${t.allow_write ? "read-write" : "read-only"}</span>`
                      : ""
                  }${
                    t.total_matching_files !== undefined
                      ? ` · ${t.returned_files ?? 0}/${t.total_matching_files} files${t.truncated ? " (truncated)" : ""}`
                      : ""
                  }</div>`
                : ""
            }
            ${
              t.patterns?.length
                ? `<div class="sec-t" style="margin-top:6px">Patterns (${t.patterns.length})</div><div class="chips">${t.patterns
                    .map((p) => `<span class="chip mono">${esc(p)}</span>`)
                    .join("")}</div>`
                : ""
            }
          </div>`
        : ""
    }
    ${
      t.rule_reason && ev?.decision === "rule_skip"
        ? `<div class="sec"><div class="sec-t">Layer 0 Rule Skip</div><div class="card mono">${esc(t.rule_reason)}</div></div>`
        : ""
    }
    ${
      turnsDetail.length || (ev?.decision_ms || 0) > 0
        ? `<div class="sec"><div class="sec-t">Per-Turn Timeline</div><div class="card">
            ${
              (ev?.decision_ms || 0) > 0
                ? `<div class="turn-row mono"><b>L1 Decision (${esc(ev?.decision_effort || "low")})</b><span>${esc(
                    fmtMs(ev?.decision_ms)
                  )}</span><span class="muted">ttfb ${esc(fmtMs(ev?.decision_ttfb_ms))} · ${esc(
                    ev?.decision || "—"
                  )} (${ev?.confidence ?? "—"})</span></div>`
                : ""
            }
            ${turnsDetail
              .map(
                (td) =>
                  `<div class="turn-row mono"><b>T${td.turn}</b><span>LLM ${esc(fmtMs(td.llm_ms))}</span><span class="muted">ttfb ${esc(
                    fmtMs(td.ttfb_ms)
                  )} · ${td.tok_per_s || 0} tok/s · ${td.reasoning_tokens || 0}rt${
                    td.tool_names?.length
                      ? ` · tools: ${esc(td.tool_names.join(", "))} (${esc(fmtMs(td.tool_io_ms))})`
                      : " · final"
                  }</span></div>`
              )
              .join("")}
          </div></div>`
        : ""
    }
    ${
      modified.length
        ? `<div class="sec"><div class="sec-t">Modified Files & Net Diffs (${modified.length})</div>${modified
            .map(
              (fm) =>
                `<div class="card"><div class="mono" style="margin-bottom:4px"><button class="chip link-btn" data-open-file="${esc(
                  fm.path
                )}">${esc(fm.rel_path || fm.path)}</button> <span class="badge ok">${esc(
                  fm.created ? "created" : fm.action
                )}</span></div>${fm.diff ? renderDiff(fm.diff) : `<div class="muted">(no diff)</div>`}</div>`
            )
            .join("")}</div>`
        : ""
    }
    ${
      steps.length
        ? `<div class="sec"><div class="sec-t">Agent Trajectory (${steps.length} tool calls)</div>${steps
            .map(
              (st) =>
                `<div class="card"><div class="mono"><b>T${st.turn}</b> · <span class="badge tool">${esc(
                  st.tool
                )}</span> <span class="badge ${st.status === "ok" ? "ok" : "err"}">${esc(
                  st.status
                )}</span> <span class="muted">${esc(fmtMs(st.elapsed_ms))} · ${esc(
                  st.summary || ""
                )}</span></div><div class="mono muted" style="margin-top:3px">${esc(
                  JSON.stringify(st.args || {})
                )}</div>${
                  st.output_preview || st.diff
                    ? `<details class="step-det"><summary>查看工具输出${st.diff ? " / 单步 Diff" : ""}</summary>${
                        st.diff ? renderDiff(st.diff) : `<pre class="code">${esc(st.output_preview || "")}</pre>`
                      }</details>`
                    : ""
                }</div>`
            )
            .join("")}</div>`
        : ""
    }
    ${
      files.length
        ? `<div class="sec"><div class="sec-t">${filesLabel} (${files.length})</div><div class="chips">${files
            .map(
              (f) =>
                `<button class="chip link-btn" data-open-file="${esc(f)}">${esc(f.split("/").slice(-2).join("/"))}</button>`
            )
            .join("")}</div></div>`
        : ""
    }
    ${
      errs.length
        ? `<div class="sec"><div class="sec-t">File Errors</div><div class="muted">${errs
            .map((e) => `${esc(e.path)}: <b>${esc(e.status)}</b>`)
            .join("<br>")}</div></div>`
        : ""
    }
    ${
      t.answer
        ? `<div class="sec"><div class="sec-t">Answer</div><pre class="code">${esc(t.answer)}</pre></div>`
        : ""
    }
    ${
      matches.length
        ? `<div class="sec"><div class="sec-t">Grep Matches (${matches.length})</div>${matches
            .map(
              (m) =>
                `<div class="card"><div class="mono" style="margin-bottom:4px"><b>${esc(m.pattern)}</b> <span class="badge ${
                  m.status === "ok" ? "ok" : "err"
                }">${esc(m.status)}</span> <span class="muted">${m.match_lines ?? 0} hits · ${m.bytes} B</span></div><pre class="code">${esc(
                  m.preview || "(no matches)"
                )}</pre></div>`
            )
            .join("")}</div>`
        : toolName === "batch_grep" && !findings.length
          ? `<div class="sec"><div class="muted">此历史 Trace 仅记录了搜索参数（共匹配 ${t.event?.total_input_bytes ?? 0} B），未保存原始命中文本；新执行的 batch_grep 将自动展示匹配预览。</div></div>`
          : ""
    }
    ${
      repoFiles.length
        ? `<div class="sec"><div class="sec-t">Repo Map (${repoFiles.length})</div><pre class="code">${esc(repoMapText)}</pre></div>`
        : ""
    }
    ${
      findings.length
        ? `<div class="sec"><div class="sec-t">Reduced Findings (${findings.length})</div>${findings
            .map(
              (f) =>
                `<div class="card"><div class="mono"><b>${esc(f.file)}</b> ${esc(f.lines)}</div><div>${esc(f.evidence)}</div></div>`
            )
            .join("")}</div>`
        : ""
    }
    ${
      cites.length
        ? `<div class="sec"><div class="sec-t">Citations</div><div class="chips">${cites
            .map(
              (c) =>
                `<button class="chip link-btn" data-open-file="${esc(parseFileLink(c))}">${esc(c)}</button>`
            )
            .join("")}</div></div>`
        : ""
    }
    ${
      t.caveats
        ? `<div class="sec"><div class="sec-t">Caveats</div><div class="muted">${esc(t.caveats)}</div></div>`
        : ""
    }
  `;
}

function renderTraceReasoning(t: TraceDoc): string {
  const ev = t.event;
  const chunks = t.chunk_reasoning || [];
  const turnReasons = t.turn_reasoning || [];
  return `
    ${
      t.rule_reason
        ? `<div class="sec"><div class="sec-t">Layer 0 Rule Gate</div><div class="muted">${esc(t.rule_reason)}</div></div>`
        : ""
    }
    <div class="sec">
      <div class="sec-t">Layer 1 Decision (${esc(ev?.decision_effort || "low")}) — ${esc(ev?.decision || "—")} (${ev?.confidence ?? "—"})</div>
      <div class="muted">${esc(ev?.reason || "—")}</div>
      ${
        t.decision_reasoning
          ? `<pre class="code">${esc(t.decision_reasoning)}</pre>`
          : `<div class="muted">无 Decision 思考链原文</div>`
      }
    </div>
    <div class="sec">
      <div class="sec-t">Layer 2 Worker (${esc(ev?.worker_effort || "max")}) Reasoning</div>
      ${
        turnReasons.length
          ? turnReasons
              .map(
                (tr) =>
                  `<div class="muted">Turn ${tr.turn}</div><pre class="code">${esc(tr.reasoning)}</pre>`
              )
              .join("")
          : t.worker_reasoning
            ? `<pre class="code">${esc(t.worker_reasoning)}</pre>`
            : chunks.length
              ? chunks.map((c, i) => `<div class="muted">Chunk ${i + 1}</div><pre class="code">${esc(c)}</pre>`).join("")
              : `<div class="muted">无 Worker 思考链原文</div>`
      }
    </div>
  `;
}

function compareModeBadge(mode?: string, usedPreEdit?: boolean): string {
  if (mode === "agent_readonly") {
    return `<span class="badge info">🔍 自由只读探索对比</span>`;
  }
  if (mode === "agent_pre_edit") {
    return `<span class="badge info">📝 改前快照 + 自由探索</span>`;
  }
  if (mode === "inline_files") {
    return `<span class="badge info">📄 静态文件内联</span>`;
  }
  if (usedPreEdit) {
    return `<span class="badge info">改前快照公平对比</span>`;
  }
  return "";
}

function renderComparisonCard(c: Comparison): string {
  const sp =
    c.speedup_ratio !== null && c.speedup_ratio !== undefined
      ? c.speedup_ratio >= 1
        ? `<span class="badge ok">FASTAgent 快 ${c.speedup_ratio}x</span>`
        : `<span class="badge err">Neon 快 ${(1 / c.speedup_ratio).toFixed(2)}x</span>`
      : "";
  const nu = c.neon_usage || {};
  const fw = c.fast_usage?.worker || {};
  const fd = c.fast_usage?.decision || {};
  const fastThink = (fw.reasoning_tokens || 0) + (fd.reasoning_tokens || 0);
  const neonThink = nu.thinking_tokens || 0;
  const neonTools = c.neon_tool_calls || [];
  return `
    <div class="cmp-box">
      <div class="cmp-head">
        <span><b>${esc(c.baseline_model)}</b> · ${esc(c.status)}</span>
        ${compareModeBadge(c.compare_mode, c.used_pre_edit_snapshot)}
        ${sp}
        <span class="mono muted">${esc(fmtTime(c.ts))}</span>
      </div>
      <div class="cmp-grid">
        <div class="cmp-col">
          <div class="cmp-col-h">FASTAgent (${esc(fmtMs(c.fast_elapsed_ms))})</div>
          <div class="muted mono">Think: ${fastThink} tok · Out: ${fw.completion_tokens || 0} tok</div>
          ${c.fast_diffs ? renderDiff(c.fast_diffs) : ""}
          <pre class="code">${esc(c.fast_response || "(empty)")}</pre>
        </div>
        <div class="cmp-col">
          <div class="cmp-col-h">Neon Baseline (${esc(fmtMs(c.neon_elapsed_ms))})</div>
          <div class="muted mono">Think: ${neonThink} tok · Out: ${nu.output_tokens || 0} tok · Tools: ${c.neon_tool_calls_count ?? neonTools.length} · Turns: ${c.neon_num_turns}</div>
          ${
            neonTools.length
              ? `<details class="step-det"><summary>查看 Neon 工具轨迹 (${neonTools.length} 次)</summary>${neonTools
                  .map(
                    (nt) =>
                      `<div class="turn-row mono"><span class="badge tool">${esc(nt.tool)}</span><span class="badge ${
                        nt.status === "ok" ? "ok" : "err"
                      }">${esc(nt.status)}</span><span class="muted">${esc(fmtMs(nt.duration_ms))}</span><span>${esc(
                        nt.summary || ""
                      )}</span></div>`
                  )
                  .join("")}</details>`
              : ""
          }
          <pre class="code">${esc(c.neon_response || "(empty)")}</pre>
        </div>
      </div>
    </div>
  `;
}

function renderTraceCompare(t: TraceDoc): string {
  const cmps = t.comparisons || [];
  const hasTask = Boolean(t.task || t.query);
  return `
    <div class="sec">
      <div class="cmp-bar">
        <select id="baseline-select" ${state.comparing ? "disabled" : ""}>
          <option value="gemini-4-neon-xhigh" ${state.baselineModel === "gemini-4-neon-xhigh" ? "selected" : ""}>gemini-4-neon-xhigh</option>
          <option value="gemini-4-neon-high" ${state.baselineModel === "gemini-4-neon-high" ? "selected" : ""}>gemini-4-neon-high</option>
          <option value="gemini-4-neon-medium" ${state.baselineModel === "gemini-4-neon-medium" ? "selected" : ""}>gemini-4-neon-medium</option>
        </select>
        <button id="btn-run-compare" class="btn primary" ${state.comparing || !hasTask ? "disabled" : ""}>
          ${state.comparing ? "Neon 运行中..." : "⚡ 用官方 Neon 重跑对比"}
        </button>
        ${
          state.comparing && state.activeCompare
            ? `<button id="btn-cancel-compare" class="btn small">取消</button>`
            : ""
        }
        ${
          state.canSendMessage && hasTask
            ? `<button id="btn-chat-redo" class="btn">💬 在当前对话让 Neon 重做</button>`
            : ""
        }
      </div>
      ${
        state.comparing && state.activeCompare
          ? `<div class="card mono">⏳ 官方 Neon (${esc(state.activeCompare.baseline_model)}) 运行中 · ${esc(
              fmtMs(state.activeCompare.elapsed_ms)
            )} · 阶段: ${esc(state.activeCompare.phase || "starting")}${
              state.activeCompare.tool_calls_count
                ? ` · 工具 ${state.activeCompare.tool_calls_count} 次${
                    state.activeCompare.last_tool ? ` (${esc(state.activeCompare.last_tool)})` : ""
                  }`
                : ""
            }${
              state.activeCompare.chars_received
                ? ` · 已输出 ${state.activeCompare.chars_received} 字符`
                : ""
            }</div>`
          : ""
      }
      ${state.compareError ? `<div class="err-box">${esc(state.compareError)}</div>` : ""}
    </div>
    ${
      cmps.length
        ? cmps.map(renderComparisonCard).join("")
        : `<div class="muted">尚未运行 Neon A/B 对比。点击上方按钮直接用官方 Gemini Neon 同题重跑并排比对。</div>`
    }
  `;
}

function renderInspector(): string {
  const t = state.trace;
  if (!state.selectedId) {
    return `<div class="inspector empty">点击左侧或上方任意一条运行记录，查看思考链、文件差异或一键与官方 Neon 做 A/B 对比。</div>`;
  }
  if (!t) {
    return `<div class="inspector empty">正在加载 Trace ${esc(state.selectedId)}...</div>`;
  }
  if (t.error) {
    return `<div class="inspector err-box">加载失败: ${esc(t.error)}</div>`;
  }
  const ev = t.event || ({} as RunEvent);
  const currentFb = t.feedback?.label || "";
  const isLocalOnly = ev.route === "local";
  const isRuleSkip = ev.stage === "rule_skip" || ev.decision === "rule_skip";
  const hideLlmTabs = isLocalOnly || isRuleSkip;
  const tab = hideLlmTabs ? "result" : state.activeTab;
  const fbButtons = isRuleSkip
    ? `
        <button class="btn small ${currentFb === "win" ? "active-ok" : ""}" data-fb="win">👍 拦截正确</button>
        <button class="btn small ${currentFb === "rule_wrong" ? "active-err" : ""}" data-fb="rule_wrong">👎 规则误判</button>
      `
    : `
        <button class="btn small ${currentFb === "win" ? "active-ok" : ""}" data-fb="win">👍 胜出</button>
        <button class="btn small ${currentFb === "route_wrong" ? "active-err" : ""}" data-fb="route_wrong">👎 路由误判</button>
        <button class="btn small ${currentFb === "edit_error" ? "active-err" : ""}" data-fb="edit_error">👎 编辑有误</button>
        <button class="btn small ${currentFb === "redundant_turns" ? "active-err" : ""}" data-fb="redundant_turns">👎 轮次冗余</button>
        <button class="btn small ${currentFb === "missing_context" ? "active-err" : ""}" data-fb="missing_context">👎 缺文件</button>
        <button class="btn small ${currentFb === "quality_gap" ? "active-err" : ""}" data-fb="quality_gap">👎 质量差距</button>
      `;
  return `
    <div class="inspector">
      <div class="insp-head">
        <div>
          <span class="mono"><b>#${esc(t.request_id)}</b></span>
          <span class="badge tool">${esc(ev.tool)}</span>
          <span class="mono muted">${esc(ev.model || (isRuleSkip ? "rule_skip" : "local"))} · total ${esc(fmtMs(ev.total_ms))}</span>
          ${ev.turns ? `<span class="mono muted">${ev.turns} turns</span>` : ""}
          ${ev.worker_ttfb_ms ? `<span class="mono muted">ttfb ${esc(fmtMs(ev.worker_ttfb_ms))}</span>` : ""}
          ${ev.tok_per_s ? `<span class="mono muted">${ev.tok_per_s} tok/s</span>` : ""}
        </div>
        <button id="btn-close-insp" class="btn small">关闭</button>
      </div>
      ${
        isLocalOnly
          ? ""
          : `<div class="fb-bar">
              ${fbButtons}
              <input id="fb-note" type="text" placeholder="归因备注（可选）" value="${esc(t.feedback?.note || "")}" />
              ${state.feedbackStatus ? `<span class="muted">${esc(state.feedbackStatus)}</span>` : ""}
            </div>`
      }
      <div class="tabs">
        <button class="tab ${tab === "result" ? "active" : ""}" data-tab="result">结果与引用</button>
        ${
          hideLlmTabs
            ? ""
            : `<button class="tab ${tab === "reasoning" ? "active" : ""}" data-tab="reasoning">思考链</button>
               <button class="tab ${tab === "compare" ? "active" : ""}" data-tab="compare">Neon A/B 对比 (${(t.comparisons || []).length})</button>`
        }
      </div>
      <div class="tab-body">
        ${
          tab === "result"
            ? renderTraceResult(t)
            : tab === "reasoning"
              ? renderTraceReasoning(t)
              : renderTraceCompare(t)
        }
      </div>
    </div>
  `;
}

function render(): void {
  const root = document.getElementById("root");
  if (!root) return;
  root.innerHTML = `
    <div class="app">
      <div class="topbar">
        <div class="title">
          <span class="dot ${state.autoRefresh ? "on" : ""}"></span>
          <b>FASTAgent Monitor</b>
        </div>
        <div class="controls">
          <button id="btn-deepseek-only" class="btn small ${state.deepseekOnly ? "primary" : ""}">${state.deepseekOnly ? "仅看 DeepSeek 执行" : "显示全部（含交还 Neon）"}</button>
          <select id="filter-stage">
            ${
              state.deepseekOnly
                ? `
                  <option value="" ${state.stageFilter === "" ? "selected" : ""}>全部 DeepSeek</option>
                  <option value="write_runs" ${state.stageFilter === "write_runs" ? "selected" : ""}>写文件任务</option>
                  <option value="read_runs" ${state.stageFilter === "read_runs" ? "selected" : ""}>纯读/分析任务</option>
                `
                : `
                  <option value="" ${state.stageFilter === "" ? "selected" : ""}>全部阶段</option>
                  <option value="agent_ok" ${state.stageFilter === "agent_ok" ? "selected" : ""}>L2 DeepSeek 成功</option>
                  <option value="write_runs" ${state.stageFilter === "write_runs" ? "selected" : ""}>L2 写文件任务</option>
                  <option value="decision_reject" ${state.stageFilter === "decision_reject" ? "selected" : ""}>L1 交还 Neon</option>
                  <option value="rule_skip" ${state.stageFilter === "rule_skip" ? "selected" : ""}>L0 规则跳过</option>
                  <option value="agent_err" ${state.stageFilter === "agent_err" ? "selected" : ""}>L2 报错/超时</option>
                  <option value="local_io" ${state.stageFilter === "local_io" ? "selected" : ""}>历史本地 IO</option>
                `
            }
          </select>
          <button id="btn-auto" class="btn small">${state.autoRefresh ? "自动刷新: ON" : "自动刷新: OFF"}</button>
          <button id="btn-refresh" class="btn small">刷新</button>
        </div>
      </div>
      ${state.lastPollError ? `<div class="err-box">${esc(state.lastPollError)}</div>` : ""}
      ${renderKpis()}
      <div class="main">
        <div class="runs-panel">${renderRunList()}</div>
        ${renderInspector()}
      </div>
    </div>
  `;
  bindEvents();
}

async function fetchRuns(): Promise<void> {
  try {
    const res = await app.callServerTool({
      name: "app_list_runs",
      arguments: {
        limit: 50,
        deepseek_only: state.deepseekOnly,
        stage_filter: state.stageFilter,
      },
    });
    const data = extractPayload(res);
    if (data && !data.error) {
      state.kpis = data.kpis || null;
      state.runs = data.runs || [];
      state.lastPollError = "";
      render();
    }
  } catch (e: any) {
    state.lastPollError = `刷新失败: ${e?.message || e}`;
    render();
  }
}

function stopComparePolling(): void {
  if (comparePollTimer !== null) {
    clearInterval(comparePollTimer);
    comparePollTimer = null;
  }
}

async function pollCompareOnce(cmpId: string): Promise<void> {
  try {
    const res = await app.callServerTool({
      name: "app_get_compare_status",
      arguments: { cmp_id: cmpId },
    });
    const job = extractPayload(res) as CompareJob | null;
    if (!job) return;
    if ((job as any).error && !job.status) {
      stopComparePolling();
      state.comparing = false;
      state.activeCompare = null;
      state.compareError = String((job as any).error);
      render();
      return;
    }
    state.activeCompare = job;
    if (job.status === "running") {
      render();
      return;
    }
    stopComparePolling();
    state.comparing = false;
    state.activeCompare = null;
    if (job.status === "done" && job.comparison) {
      if (state.trace && state.trace.request_id === job.request_id) {
        const existing = (state.trace.comparisons || []).filter(
          (c) => c.cmp_id !== job.comparison!.cmp_id
        );
        state.trace.comparisons = [job.comparison, ...existing];
      }
      await fetchRuns();
    } else if (job.status === "error") {
      state.compareError = `${job.error || "compare_failed"}${job.detail ? `: ${job.detail}` : ""}`;
    }
    render();
  } catch (e: any) {
    stopComparePolling();
    state.comparing = false;
    state.activeCompare = null;
    state.compareError = String(e?.message || e);
    render();
  }
}

function startComparePolling(cmpId: string): void {
  stopComparePolling();
  comparePollTimer = setInterval(() => {
    void pollCompareOnce(cmpId);
  }, 2000);
}

async function openTrace(rid: string): Promise<void> {
  state.selectedId = rid;
  state.trace = null;
  state.compareError = "";
  state.feedbackStatus = "";
  stopComparePolling();
  state.comparing = false;
  state.activeCompare = null;
  render();
  try {
    const res = await app.callServerTool({
      name: "app_get_trace",
      arguments: { request_id: rid },
    });
    const data = extractPayload(res);
    if (data) {
      state.trace = data;
      if (data.active_compare && data.active_compare.status === "running") {
        state.activeCompare = data.active_compare;
        state.comparing = true;
        startComparePolling(data.active_compare.cmp_id);
      }
      render();
    }
  } catch (e: any) {
    state.trace = { request_id: rid, error: String(e?.message || e) };
    render();
  }
}

async function submitFeedback(label: string): Promise<void> {
  if (!state.selectedId) return;
  const noteEl = document.getElementById("fb-note") as HTMLInputElement | null;
  const note = noteEl ? noteEl.value : "";
  state.feedbackStatus = "保存中...";
  render();
  try {
    const res = await app.callServerTool({
      name: "app_save_feedback",
      arguments: { request_id: state.selectedId, label, note },
    });
    const data = extractPayload(res);
    if (data?.status === "ok") {
      state.feedbackStatus = "已保存";
      if (state.trace) state.trace.feedback = data.feedback;
      await fetchRuns();
    } else {
      state.feedbackStatus = data?.error || "保存失败";
    }
  } catch (e: any) {
    state.feedbackStatus = String(e?.message || e);
  }
  render();
}

async function runCompare(): Promise<void> {
  if (!state.selectedId || state.comparing) return;
  state.comparing = true;
  state.compareError = "";
  state.activeCompare = null;
  render();
  try {
    const res = await app.callServerTool({
      name: "app_start_neon_compare",
      arguments: {
        request_id: state.selectedId,
        baseline_model: state.baselineModel,
      },
    });
    const data = extractPayload(res) as CompareJob | null;
    if (!data || ((data as any).error && !data.cmp_id)) {
      state.comparing = false;
      state.compareError = data
        ? `${(data as any).error}${(data as any).detail ? `: ${(data as any).detail}` : ""}`
        : "start_compare_failed";
      render();
      return;
    }
    state.activeCompare = data;
    if (data.status === "running") {
      startComparePolling(data.cmp_id);
      render();
    } else {
      await pollCompareOnce(data.cmp_id);
    }
  } catch (e: any) {
    state.comparing = false;
    state.activeCompare = null;
    state.compareError = String(e?.message || e);
    render();
  }
}

async function cancelCompare(): Promise<void> {
  const cmpId = state.activeCompare?.cmp_id;
  if (!cmpId) return;
  stopComparePolling();
  try {
    await app.callServerTool({
      name: "app_cancel_neon_compare",
      arguments: { cmp_id: cmpId },
    });
  } catch {
  }
  state.comparing = false;
  state.activeCompare = null;
  render();
}

async function sendRedoMessage(): Promise<void> {
  if (!state.trace) return;
  const taskText = state.trace.task || state.trace.query || "";
  const files = (state.trace.files_resolved || []).join(", ");
  const cwdLine = state.trace.cwd ? `\n工作区：${state.trace.cwd}` : "";
  const modified = (state.trace.files_modified || []).map((m) => m.rel_path || m.path).join(", ");
  const modLine = modified ? `\n注意：FASTAgent 已修改磁盘文件：${modified}（请审阅现状或对比其 Diff）。` : "";
  const msg = `刚才 FASTAgent (#${state.trace.request_id}) 的处理结果不够理想。请不要调用 FASTAgent，由你（Gemini Neon）直接独立重做以下任务以便对比效果：\n任务：${taskText}${cwdLine}${files ? `\n相关文件：${files}` : ""}${modLine}`;
  try {
    await app.sendMessage({
      role: "user",
      content: [{ type: "text", text: msg }],
    });
  } catch (e: any) {
    state.compareError = `发送失败: ${e?.message || e}`;
    render();
  }
}

async function openFileInPane(filePath: string): Promise<void> {
  if (!filePath.startsWith("/")) return;
  try {
    await app.request(
      {
        method: "com.google.antigravity/toggle-aux-pane",
        params: { tabType: "fileView", uri: `file://${filePath}` },
      },
      {} as any
    );
  } catch {
  }
}

function bindEvents(): void {
  document.getElementById("btn-deepseek-only")?.addEventListener("click", () => {
    state.deepseekOnly = !state.deepseekOnly;
    if (
      state.deepseekOnly &&
      ["rule_skip", "decision_reject", "agent_err", "local_io"].includes(state.stageFilter)
    ) {
      state.stageFilter = "";
    }
    void fetchRuns();
  });
  document.getElementById("btn-refresh")?.addEventListener("click", () => {
    void fetchRuns();
  });
  document.getElementById("btn-auto")?.addEventListener("click", () => {
    state.autoRefresh = !state.autoRefresh;
    render();
  });
  document.getElementById("filter-stage")?.addEventListener("change", (e) => {
    state.stageFilter = (e.target as HTMLSelectElement).value;
    void fetchRuns();
  });
  document.querySelectorAll<HTMLElement>(".run-row").forEach((el) => {
    el.addEventListener("click", () => {
      const rid = el.dataset.rid;
      if (rid) void openTrace(rid);
    });
  });
  document.getElementById("btn-close-insp")?.addEventListener("click", () => {
    state.selectedId = "";
    state.trace = null;
    render();
  });
  document.querySelectorAll<HTMLElement>(".tab").forEach((el) => {
    el.addEventListener("click", () => {
      const tab = el.dataset.tab as "result" | "reasoning" | "compare";
      if (tab) {
        state.activeTab = tab;
        render();
      }
    });
  });
  document.querySelectorAll<HTMLElement>("[data-fb]").forEach((el) => {
    el.addEventListener("click", () => {
      const lbl = el.dataset.fb;
      if (lbl) void submitFeedback(lbl);
    });
  });
  document.getElementById("baseline-select")?.addEventListener("change", (e) => {
    state.baselineModel = (e.target as HTMLSelectElement).value;
  });
  document.getElementById("btn-run-compare")?.addEventListener("click", () => {
    void runCompare();
  });
  document.getElementById("btn-cancel-compare")?.addEventListener("click", () => {
    void cancelCompare();
  });
  document.getElementById("btn-chat-redo")?.addEventListener("click", () => {
    void sendRedoMessage();
  });
  document.querySelectorAll<HTMLElement>("[data-open-file]").forEach((el) => {
    el.addEventListener("click", () => {
      const p = el.dataset.openFile;
      if (p) void openFileInPane(p);
    });
  });
}

app.ontoolinput = () => {
  render();
};

app.ontoolresult = (result) => {
  const data = extractPayload(result);
  if (data && (data.kpis || data.runs)) {
    state.kpis = data.kpis || null;
    state.runs = data.runs || [];
    render();
  } else {
    void fetchRuns();
  }
};

app.onhostcontextchanged = (ctx) => {
  if (ctx.theme) applyDocumentTheme(ctx.theme);
  if (ctx.styles?.variables) applyHostStyleVariables(ctx.styles.variables);
};

async function init(): Promise<void> {
  render();
  await app.connect();
  const ctx = app.getHostContext();
  if (ctx?.theme) applyDocumentTheme(ctx.theme);
  if (ctx?.styles?.variables) applyHostStyleVariables(ctx.styles.variables);
  const caps = app.getHostCapabilities();
  state.canSendMessage = Boolean(caps && (caps as any).message);
  await fetchRuns();
  setInterval(() => {
    if (state.autoRefresh && !state.comparing) {
      void fetchRuns();
    }
  }, 3000);
}

void init();
