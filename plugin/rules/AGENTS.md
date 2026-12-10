---
trigger: always_on
---

When exploring codebases, logs, or documents, prefer `FASTAgent` MCP tools (strictly read-only):
- Use `repo_map` for initial directory/symbol orientation instead of serial `ls`/`find` calls.
- Use `batch_read` for 2+ files/line ranges and `batch_grep` for 2+ concurrent patterns (<=40 KB raw local; >40 KB + `query` uses parallel DeepSeek V4.1 Flash `max` reduction).
- Use `fast_solve` to delegate independent read-only tasks in DeepSeek V4.1 Flash `max` sweet spots (scoped code/tests/bug fixes, high-recall security clue scanning, literature/doc summarization & drafting), gated by DeepSeek V4.1 Flash `low` decision model. Pass `files` paths directly so `FASTAgent` reads them locally; if `status=="local_required"`, continue in your primary model.
- Keep precision work in your primary frontier model verbatim (`force_mode="raw"` / direct handling): architecture/agentic design, security false-positive triage & exploit/patch verification, complex data/table analysis, and all final edits. Always treat `mode="reduced"` strictly as an index.
