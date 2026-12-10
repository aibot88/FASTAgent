---
trigger: always_on
---

`FASTAgent` exposes a unified sub-agent tool `fast_solve` powered by DeepSeek V4.1 Flash (`Layer 0` local rule filter -> `Layer 1` `low` Decision Gate -> `Layer 2` `max` multi-turn read-write agent with internal `repo_map`, `batch_grep`, `batch_read`, `edit_file`, and `write_file`).

- Delegate sweet-spot tasks directly via `fast_solve(task, cwd, files?, allow_write=True)`:
  - Scoped feature/script implementation, bug fixes, refactors, unit tests, and documentation edits (read-write inside `cwd`).
  - Bulk codebase/file/log/paper reading, searching, summarization, and high-recall security clue scanning (`allow_write=False` when read-only).
  - Do NOT pre-read or duplicate files before calling `fast_solve`; pass `cwd` (and optional `files` paths) so `FASTAgent` explores, reads, and edits autonomously.
- Skip `fast_solve` and handle directly in your primary frontier model (or other specialized tools) when the task is:
  - General conversation, quick single-file checks, terminal/shell/git/build commands, browser UI, or external MCP actions (`lark`, `zotero`, etc.).
  - System/multi-agent architecture design, security false-positive triage or exploit/patch verification, complex data/spreadsheet analysis, or if `fast_solve` returns `status=="local_required"`.
- After `fast_solve` modifies files, verify with terminal tests/builds in your primary model if needed (because `fast_solve` has no shell execution).
