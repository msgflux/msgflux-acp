# Changelog

## [0.1.0] - 2026-12-25

Initial release of `msgflux-acp`.

### Features

- ACP v1 stdio server bridged to `msgflux.runtime.service.AgentService`, with
  streaming message/thought/tool updates, cancellation, and session-scoped
  permission prompts including captured child agents.
- MCP `stdio` server support in `session/new`, bounded JSON-RPC framing and
  payloads, and stdout isolation for the `msgflux-acp` CLI.
- Async `ACPClient` with ordered per-session update dispatch, permission
  scoping, and `ACPAgent` msgflux tool wrapper.
