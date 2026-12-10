<div align="center">

# ⚡ FASTAgent

**High-Speed Read-Only Sub-Agent & Telemetry MCP Server for Antigravity**

*Accelerate your frontier coding agent without sacrificing precision — powered by a two-stage **DeepSeek V4.1 Flash** (`low` Decision → `max` Worker/Reducer) architecture and an interactive **FASTAgent Monitor** MCP App.*

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![MCP Server](https://img.shields.io/badge/MCP-FastMCP%20%2B%20UI%20App-00ADD8?style=for-the-badge)](https://modelcontextprotocol.io/)
[![DeepSeek V4.1 Flash](https://img.shields.io/badge/Engine-DeepSeek%20V4.1%20Flash-6366F1?style=for-the-badge)](https://www.deepseek.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)](LICENSE)

</div>

---

## 🎯 Why FASTAgent?

Frontier models (such as **Gemini Neon**) deliver top-tier architectural reasoning, agentic orchestration, and final edit precision—but using a heavy frontier model for serial file reads, multi-pattern greps, log scanning, and first-pass summarization adds seconds of prefill and round-trip latency on every turn.

**FASTAgent** solves this as a **strictly read-only MCP server** with built-in routing and observability:

1. **Zero-Latency Local Fast Path**: Reads/greps `<= 40 KB` return raw, exact local text in milliseconds with zero LLM overhead.
2. **Two-Stage DeepSeek V4.1 Flash Pipeline**:
   - **Decision Gate (`reasoning_effort: "low"`)**: Evaluates context, task complexity, and confidence (`min_confidence >= 0.7`) in ~1–2s. If the task is outside the fast sweet spot, it returns `status: "local_required"` so your frontier model takes over immediately.
   - **Parallel Worker / Map-Reduce (`reasoning_effort: "max"`)**: Fans out large batches (`> 40 KB`) or scoped read-only tasks across up to `max_concurrency` parallel DeepSeek V4.1 Flash `max` workers with exact `file:line` citations.
3. **Automatic Observability & One-Click A/B Benchmarking**: Every tool call is automatically traced to local JSON (`logs/traces/`) and visualized in the embedded **FASTAgent Monitor** MCP App—complete with waterfall timelines, reasoning traces, quality ratings, and **1-click Gemini Neon A/B comparison**.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A["Frontier Model (Antigravity / MCP Client)"] -->|"repo_map / batch_read / batch_grep / fast_solve"| B["FASTAgent MCP Server"]
    B -->|"<= 40 KB or force_mode=raw"| C["Local Fast Path (ripgrep + Python AST)"]
    B -->|"> 40 KB + query / fast_solve"| D["Decision Gate: DeepSeek V4.1 Flash (low)"]
    D -->|"confidence < 0.7 or out-of-scope"| E["Return local_required -> Frontier Model"]
    D -->|"in sweet spot"| F["Parallel Worker / Reducer: DeepSeek V4.1 Flash (max)"]
    C --> G["Telemetry Store (logs/traces + comparisons)"]
    F --> G
    G --> H["FASTAgent Monitor (MCP App UI)"]
    H -->|"1-Click A/B Compare"| I["Headless Frontier Baseline (agy)"]
```

---

## 🧭 Task Routing Matrix (Sweet-Spot Guide)

Based on **LiveBench**, **SWE-bench Verified**, and **CyberGym** capability profiles, FASTAgent routes high-volume read-only and scoped tasks to DeepSeek V4.1 Flash while reserving precision-critical work for your primary frontier model:

| Category | Route to **FASTAgent** (`DeepSeek V4.1 Flash max`) | Keep on **Primary Frontier Model** (`Gemini Neon`) |
| :--- | :--- | :--- |
| **Codebase Exploration** | `repo_map`, multi-file `batch_read`, multi-pattern `batch_grep` | Cross-repo architecture design & subtle state invariants |
| **Coding & Tests** | Scoped module summaries, unit test drafting, localized bug triage | Multi-file refactors, final edits, complex build/test orchestration |
| **Security & Auditing** | High-recall clue scanning, sink/source enumeration across many files | False-positive triage, exploitability proof, patch verification |
| **Documents & Research** | Paper/log/doc summarization, structured extraction, first drafts | Deep synthesis across conflicting sources & final decisions |

---

## 🛠️ Core MCP Tools & Monitor App

| Tool | Purpose | Key Behavior |
| :--- | :--- | :--- |
| `repo_map` | Instant directory & symbol map | Uses `rg` + Python AST (`class` / `def` / `async def`) to orient without serial `ls`/`find`. |
| `batch_read` | Multi-file / line-range reader | Reads up to 50 files (`2 MB` cap); returns raw local text `<= 40 KB`, or `max` map-reduce when `> 40 KB` + `query`. |
| `batch_grep` | Concurrent regex search | Runs multiple `ripgrep` patterns in parallel with context lines and optional `query` reduction. |
| `fast_solve` | Scoped read-only sub-agent | Runs `low` Decision Gate → `max` Worker with SSE streaming, exact citations, and `local_required` fallback. |
| `open_monitor` | Interactive MCP App UI | Launches **FASTAgent Monitor** (`544 KB` self-contained bundle) inside the chat/side pane. |

### Inside FASTAgent Monitor

- **Run List & Filters**: Filter by tool, status (`ok`, `local_required`, `error`), or mode (`raw`, `reduced`, `solved`).
- **Waterfall & Token Telemetry**: Inspect Decision latency, Worker latency, total duration, and prompt/completion/reasoning tokens.
- **Full Trace Inspector**: View prompts, raw vs. reduced payloads, `reasoning_content`, and exact `file:line` citations.
- **1-Click Neon A/B Comparison**: Re-run any `batch_read`, `batch_grep`, or `fast_solve` trace against headless `agy` (Gemini Neon) side-by-side and rate quality (`good` / `ok` / `bad`).

### Observed Benchmark Snapshot

In a live `fast_solve` A/B comparison on configuration validation analysis:
- **FASTAgent (`DeepSeek V4.1 Flash low -> max`)**: **13.0s**
- **Gemini Neon (`agy` headless baseline)**: **19.9s**
- **Speedup**: **1.53x faster** with matching file-and-line citation accuracy.

---

## 🚀 Quick Start (3 Steps)

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/aibot88/FASTAgent.git
cd FASTAgent
uv venv --python python3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

### 2. Configure Locally (`config.local.json`)

```bash
cp config.example.json config.local.json
export FASTAGENT_API_KEY="your-deepseek-compatible-api-key"
```

Edit `config.local.json` to set your `base_url`, `model`, and optional `proxy`. `config.local.json` and `logs/` are gitignored by default.

### 3. Register as an Antigravity Plugin (or Standard MCP)

Copy the templates from [`plugin/`](plugin/) into your Antigravity plugins directory and replace `/path/to/FASTAgent` with your local clone path:

```json
{
  "mcpServers": {
    "FASTAgent": {
      "command": "/path/to/FASTAgent/.venv/bin/python",
      "args": [
        "/path/to/FASTAgent/server.py"
      ],
      "env": {
        "FASTAGENT_CONFIG": "/path/to/FASTAgent/config.local.json"
      }
    }
  }
}
```

Then ask your agent: `"Open FASTAgent Monitor"` (calls `open_monitor`).

---

## 🔒 Security & Privacy Guarantees

- **Strictly Read-Only**: Zero write, edit, or arbitrary shell execution tools exposed to the LLM.
- **Sensitive Path Protection**: `is_sensitive_path()` blocks `.env`, `.pem`, `.key`, `.p12`, `.pfx`, `id_rsa`, `id_ed25519`, `.npmrc`, `.netrc`, `credentials`, and `secrets` from ever being read or sent to an external API.
- **Credential Hygiene**: Supports `FASTAGENT_API_KEY` / `DEEPSEEK_API_KEY` env vars or macOS Keychain (`fastagent-deepseek`), never storing secrets in tracked config files.
- **SSRF Guard**: Local HTTP endpoints are blocked unless `allow_local_http: true` is explicitly configured.

---

## 🧪 Development & Testing

```bash
.venv/bin/python -m unittest discover -s tests -v
```

To rebuild the self-contained MCP App UI after editing [`ui/src/app.ts`](ui/src/app.ts):

```bash
cd ui && npm install && node build.mjs
```

---

## 📄 License

[MIT](LICENSE)
