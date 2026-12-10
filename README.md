<div align="center">

# ⚡ FASTAgent v2

**Unified Read-Write Sub-Agent & Telemetry MCP Server for Antigravity**

*Accelerate your frontier coding agent without sacrificing precision — powered by a 3-layer **DeepSeek V4.1 Flash** architecture (`Layer 0` Rule Filter → `Layer 1` `low` Decision Gate → `Layer 2` `max` Multi-Turn Read-Write Tool-Calling Sub-Agent) and the interactive **FASTAgent Monitor** MCP App.*

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![MCP Server](https://img.shields.io/badge/MCP-FastMCP%20%2B%20UI%20App-00ADD8?style=for-the-badge)](https://modelcontextprotocol.io/)
[![DeepSeek V4.1 Flash](https://img.shields.io/badge/Engine-DeepSeek%20V4.1%20Flash-6366F1?style=for-the-badge)](https://www.deepseek.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)](LICENSE)

</div>

---

## 🎯 Why FASTAgent v2?

In v1, exposing `repo_map`, `batch_read`, and `batch_grep` at the same top level as `fast_solve`—and restricting `fast_solve` to read-only—meant the primary frontier model kept calling low-level read tools itself and rarely delegated actual work to DeepSeek.

**FASTAgent v2** collapses the entire surface into a **1 + 1 MCP design** (`fast_solve` + `open_monitor`):

1. **Layer 0 — Deterministic Rule Pre-Filter (0ms, 0 LLM calls)**: Non-sweet-spot requests (general chat, browser/GUI/SaaS workflows, pure terminal/ops commands, or missing workspace/files) are rejected locally in milliseconds before touching any LLM.
2. **Layer 1 — Decision Gate (`reasoning_effort: "low"`)**: Evaluates scoped complexity and confidence (`min_confidence >= 0.7`). Out-of-scope tasks immediately return `status: "local_required"` for Gemini Neon.
3. **Layer 2 — Read-Write Tool-Calling Sub-Agent (`reasoning_effort: "max"`)**: Runs an autonomous multi-turn OpenAI `tool_calls` loop inside `cwd` using internal `repo_map`, `batch_grep`, `batch_read`, `edit_file`, and `write_file` (up to `max_agent_turns`), then returns the summary, `files_modified` diffs, and full step trajectory. Shell/terminal execution remains strictly on the host frontier model.

---

## 🏗️ v2 Architecture

```mermaid
flowchart LR
    A["Primary Frontier Model (Gemini Neon / MCP Client)"] -->|"fast_solve(task, cwd, files?, allow_write?)"| B["Layer 0: Local Rule Pre-Filter (0ms)"]
    B -->|"non-sweet-spot"| E["Return local_required -> Frontier Model"]
    B -->|"sweet-spot candidate"| C["Layer 1: Decision Gate (DeepSeek V4.1 Flash low)"]
    C -->|"neon or confidence < 0.7"| E
    C -->|"deepseek"| D["Layer 2: Multi-Turn Sub-Agent (DeepSeek V4.1 Flash max)"]
    D <-->|"tool_calls"| F["Internal Workspace Tools: repo_map / batch_grep / batch_read / edit_file / write_file"]
    D -->|"answer + diffs + trajectory"| G["Telemetry Store (logs/traces + comparisons)"]
    G --> H["FASTAgent Monitor (MCP App UI)"]
    H -->|"1-Click A/B Compare"| I["Headless Frontier Baseline (agy)"]
```

---

## 🧭 Task Routing Matrix (Sweet-Spot Guide)

| Category | Delegate to **`fast_solve`** (`DeepSeek V4.1 Flash max`) | Keep on **Primary Frontier Model** (`Gemini Neon`) |
| :--- | :--- | :--- |
| **Code & Tests (Read-Write)** | Scoped feature implementation, single/few-file bug fixes, refactors, unit tests, scripts, docs | Multi-module architecture design, complex build/test orchestration, final acceptance |
| **Exploration & Auditing** | Bulk codebase/log/paper reading, multi-pattern searches, high-recall security clue scanning | False-positive triage, complex exploitability proofs, patch verification |
| **Host / Non-File Work** | Skipped at Layer 0 in `0ms` (never calls Decision LLM) | General Q&A, terminal/git/docker commands, browser UI, external MCP tools |

---

## 🛠️ MCP Surface & Internal Sub-Agent Tools

| Exposed MCP Tool | Purpose |
| :--- | :--- |
| `fast_solve` | Unified entry point (`task`, `cwd`, `files`, `context`, `allow_write`, `skip_decision`). Runs Layer 0 → Layer 1 → Layer 2 autonomously. |
| `open_monitor` | Launches the interactive **FASTAgent Monitor** MCP App (defaults to **DeepSeek Agent** runs, with toggle for historical local IO traces). |

Inside `fast_solve`, DeepSeek V4.1 Flash `max` autonomously orchestrates:
- `repo_map` — workspace directory tree + Python/JS/TS symbol map
- `batch_grep` — concurrent `ripgrep` pattern search
- `batch_read` — line-numbered multi-file/range reader
- `edit_file` — atomic exact-target replacement inside `cwd` with unified diff
- `write_file` — atomic file creation/overwrite inside `cwd` with unified diff (disabled when `allow_write=False`)

### Inside FASTAgent Monitor

- **Default Agent-Only Filter**: Focuses on real DeepSeek runs (`仅看 DeepSeek Agent`) with one-click toggle to view historical local IO logs.
- **Agent Trajectory & Diffs**: Inspect every tool call (`T1 repo_map`, `T2 batch_read`, `T3 edit_file`), execution time, and unified file diffs right in the inspector.
- **Per-Turn Reasoning & 1-Click Neon A/B**: View `Layer 0` rule status, `Layer 1` Decision reasoning, `Layer 2` per-turn `reasoning_content`, and run head-to-head comparisons against `agy` (`gemini-4-neon-xhigh`).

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

Edit `config.local.json` to set your `base_url`, `model`, `max_agent_turns`, and optional `proxy`. `config.local.json` and `logs/` are gitignored by default.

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

## 🔒 Security & Workspace Confinement

- **No Shell Execution**: `fast_solve` has zero terminal/command execution tools; shell verification remains with the host model.
- **Strict `cwd` Confinement**: All internal reads and writes resolve symlinks/relative paths and block anything escaping `cwd`.
- **Sensitive Path Protection**: `.git/`, `.env`, `.pem`, `.key`, `.p12`, `.pfx`, `id_rsa`, `id_ed25519`, `.npmrc`, `.netrc`, `credentials`, and `secrets` are blocked for both reads and writes.
- **Credential Hygiene**: Reads API keys from `FASTAGENT_API_KEY` / `DEEPSEEK_API_KEY` or macOS Keychain (`fastagent-deepseek`).

---

## ⚡ Antigravity Routing & Latency Hygiene

[`plugin/rules/AGENTS.md`](plugin/rules/AGENTS.md) also ships hardcoded routing and latency hygiene rules inspired by [`INK-Q/agy-fast`](https://github.com/INK-Q/agy-fast), layered on top of FASTAgent's 3-layer gating:

- **Allowlisted `read_file` Hybrid Routing**: Small/single-file reads (`1–2` files `<=800` lines or known ranges) stay on Antigravity's locally allowlisted `read_file` (`0` cloud safety reviews), while scoped multi-step tasks batch into `fast_solve`.
- **Zero Blind Schema Reads**: Inline schemas in `AGENTS.md` skip extra tool-schema file reads on first call.
- **Plan-Mode Write Guard**: Blocks `allow_write=True` during read-only Plan Mode.
- **Image & Cache/SSE Hygiene**: Enforces `>150k`-token image delegation, `3–5` file write-batch splitting under `120s` SSE limits, and compact subagent reporting.
- **Noisy-File Exclusions**: Internal `batch_grep` skips lockfiles (`package-lock.json`, `yarn.lock`, `uv.lock`, `Cargo.lock`, etc.), `*.min.{js,css,mjs,cjs}`, and `*.map` by default unless explicitly targeted via `glob`.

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
