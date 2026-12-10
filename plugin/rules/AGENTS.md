---
trigger: always_on
---

# FASTAgent Routing & Latency Hygiene Rules

Built-in `read_file` is locally allowlisted by `agy_tool_safety` (**0** cloud `sir_flash_lite` review, ~7ms, **46 KB / 800 lines**), while MCP tools, `edit_file`, `write_file`, and shell commands escalate to serial cloud review (~1.1–1.5s). Batching scoped multi-step file work into 1 `fast_solve` call cuts round-trips and safety reviews to `1/N`.

`fast_solve` enforces 3-layer gating: **Layer 0** local regex pre-filter (0ms, 0 LLM calls) -> **Layer 1** DeepSeek V4.1 Flash `low` Decision Gate -> **Layer 2** DeepSeek V4.1 Flash `max` multi-turn read-write sub-agent (internal `repo_map`, `batch_grep`, `batch_read`, `edit_file`, `write_file`; NO shell).

| Task | Preferred Tool |
| :--- | :--- |
| `1–2` unknown files `<=800` lines | Built-in `read_file` (parallel, whole file; omit `StartLine`/`EndLine`) |
| Known ranges (4–8 scattered) OR `>800`-line sections | Built-in `read_file` (parallel `StartLine`/`EndLine`: `<=200` pinpoint, `400–800` contiguous/edit) |
| Scoped read-write coding tasks (feature/script implementation, bug fixes, single/few-file refactors, unit tests, docs) | `fast_solve(task, cwd, files?, allow_write=True)` |
| Bulk exploration/reading/searching/summarization/high-recall security clue scanning (`>=3` files / multi-pattern sweep / large logs or papers) | `fast_solve(task, cwd, files?, allow_write=False)` |
| General chat, terminal/shell/git/build commands, browser UI, external MCP (`lark`/`zotero`), architecture design, security false-positive triage & exploit/patch verification, complex data/spreadsheet analysis, or `status=="local_required"` | Skip `fast_solve` completely (0 Decision LLM overhead) and handle in primary model |

## Rules

1. **Direct call, inline schema & `cwd`**: Call `call_mcp_tool(ServerName="FASTAgent_FASTAgent", ToolName="fast_solve", ...)` directly using the inline schema below—never waste a turn reading `mcp/FASTAgent_FASTAgent/*.json`. Always pass explicit `cwd` (especially Desktop 2.0 / Hub); do not pre-read or duplicate files before calling `fast_solve`; avoid 2 parallel `fast_solve` calls editing overlapping files.
2. **Plan-Mode & write-verification boundary**: Never call `fast_solve` with `allow_write=True` in read-only Plan Mode (use `allow_write=False` for read-only analysis, or defer writes to execution). Because `fast_solve` has no shell execution, run targeted verification commands (tests/builds/lints) in the primary model after code edits.
3. **Smart image hygiene (>150k TTFT cliff)**: Direct image reads are fine in **<150k-token sessions** for **1–2 UI/design screenshots** needing pixel-accurate judgment (suggest `/compact` before transitioning into long coding). In **>150k-token sessions** or **bulk screenshot/QA/OCR audits**, loading `.png`/`.jpg`/`.webp` into the main session invalidates prompt cache and triggers a **3–7x TTFT cliff (40–97s/turn)**—delegate those to a subagent returning **text-only** findings.
4. **Context, cache & SSE hygiene**: Keep subagent reports concise; never emit solo `update_steps`/`update_focus` turns (always pair with a tool call). Avoid mid-session model/effort/Plan-Mode toggling (triggers Desktop prompt-cache reset). Keep `run_command` checks fast & targeted (`<=45s`, no `>60s` blocking watchers/servers; prefer `CI=1` for non-interactive test runners); for `<=10s` `run_command`, set `WaitMsBeforeAsync` to `5000–10000`. Split large multi-file write batches (`~3–5` large files / `~4k–6k` output tokens/turn) to stay under `120s` SSE drops. When truncated/offloaded output reports a file path, inspect only needed ranges with `read_file(StartLine, EndLine)`. Past `~150k–250k` tokens (or `~15+` turns), suggest `/compact` or a fresh session instead of drifting to `~500k` auto-compaction.
5. **Subagent briefing**: When invoking native subagents, brief them to use parallel `read_file` (whole `<=800` lines; `<=200` pinpoint / `400–800` contiguous), follow Rule 3 image hygiene, and return concise text-only summaries.

## Quick Schemas (`ServerName: "FASTAgent_FASTAgent"`)

- `fast_solve`: `{ task: string, cwd?: string, files?: string[], context?: string, allow_write?: boolean, skip_decision?: boolean }`
- `open_monitor`: `{ limit?: number, llm_only?: boolean }`
