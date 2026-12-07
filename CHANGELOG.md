# Changelog

## Unreleased

- Fixed Remote `/session new` and `/session resume` by wiring the same session
  callbacks used by the TUI. Session switches now activate the new writable
  handle before closing the old one, and numeric resume indices resolve from
  the current session list.
- Moved Remote message setup inside the protected run lifecycle and added a
  final task-exception bridge, so journal/setup failures are reported to the
  browser and always release the streaming UI instead of leaving it stuck.
- Added a browser Cancel action backed by active task cancellation.
- Restored Textual's native TUI driver as the default; the scrollback-preserving
  custom driver is now explicit via `--no-alt-screen` compatibility mode.
- Fixed Windows environment prompts to report the actual `COMSPEC` command
  shell instead of claiming Bash, and removed the hard-coded `/status` version.
- Fixed OpenAI-compatible streaming usage accounting for providers such as
  DeepSeek. Usage is now collected from every chunk and emitted once when the
  stream closes, covering both a dedicated usage-only chunk and usage attached
  to the final choice chunk. The adapter also preserves `tool_calls` and
  `length` as `tool_use` and `max_tokens` stop reasons.
- Added deterministic regression tests for both Chat Completions usage layouts
  so Remote `/status`, Session totals and privacy-safe run logs receive the same
  non-zero token counts.

## 0.3.0 - 2026-08-13

### Runtime and correctness

- Unified Agent execution semantics across TUI, non-interactive CLI and Remote.
- Persisted CLI/Remote sessions, tool messages, compact boundaries and token totals.
- Added transient conversation messages and identity-based SessionJournal synchronization.
- Fixed stale background memory consolidation APIs and removed Shell access from consolidation.
- Fixed Skill fork recent/full context and sub-agent permission inheritance.
- Fixed cancellation handling so cancelled tool tasks cannot be mistaken for successful results.
- Removed a dead TUI background-adoption branch that passed an asyncio task where an Agent was required.
- Registered the previously unreachable `/review` command.

### Reliability and security

- Added cross-platform Bash process-tree termination on timeout/cancellation.
- Made Remote cancellation cancel the active Agent task and clean pending permissions/MCP.
- Hardened dangerous command detection for POSIX, cmd.exe and PowerShell destructive cases.
- Restricted the read-only command allowlist to exact proven forms.
- Added strict config/Hook validation, HTTP/SSE MCP transport support and minimal MCP child environments.
- Added atomic writes for files, session metadata, permission rules, team state and worktree state.
- Added race-safe consolidation locking and HTTP Hook scheme validation.
- Upgraded and constrained dependencies; locked environment passes pip-audit with no known vulnerabilities at release verification time.

### Operability and differentiation

- Added `codetrail init` and packaged config template.
- Added offline `codetrail doctor` diagnostics.
- Added privacy-preserving JSONL run telemetry and `runs/run` inspection commands.
- Added four deterministic offline Agent evaluations via `codetrail eval`.
- Implemented Agent Hook actions instead of returning stub success.
- Added cross-platform CI, Ruff import/correctness gates, zero-diagnostic `ty` type checking, Bandit, pip-audit, coverage threshold and package build.
- Added installation, architecture, and testing guides.

### Compatibility notes

- URL-based MCP defaults to Streamable HTTP; set `transport: sse` only for legacy SSE servers.
- `npx` is not treated as a safe read-only Bash command.
- `-p` rejects permission prompts unless `--yes` is explicitly supplied.
- Configuration typos now fail startup instead of being silently ignored.
