# CLAUDE.md

All project rules live in `AGENTS.md`, shared with Codex. Edit them there, not here.

@AGENTS.md

## Claude Code specifics

- Node.js may not be installed system-wide on the owner's Windows machine. Say
  which Node ran the frontend tests, or that they ran only in CI, rather than
  implying they passed.
- Prefer the built-in browser preview to check interface changes, and re-run
  `tools/ui_audit.js` in the page after visual changes.
- Commit trailer: `Co-Authored-By: Claude <noreply@anthropic.com>`, or the
  exact trailer your session instructions specify.
