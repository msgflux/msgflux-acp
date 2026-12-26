# msgflux-acp

Agent Client Protocol (ACP) integration for
[msgflux](https://github.com/msgflux/msgflux).

The package exposes msgflux Agents over ACP v1 stdio JSON-RPC for editors and
terminals, and provides an async Python ACP client plus a msgflux tool wrapper.
It uses `msgspec` and the standard library asyncio stack, without an external
ACP SDK.

## Install

```bash
uv add msgflux-acp
```

Requires `msgflux[coding]>=1.0.0rc9`, which provides the shared manifest
service builder and coding-agent extras used by the CLI. For local development
against a msgflux checkout:

```bash
uv pip install -e "../msgflux[coding]"
uv pip install -e .
```

## Serve A msgflux Agent Over ACP

The `msgflux-acp` console script speaks ACP v1 over newline-delimited JSON on
stdin/stdout. Select a local service manifest or a custom agent factory:

```bash
msgflux-acp --config ~/.msgflux/config.toml --agent-id coding
```

```bash
msgflux-acp --factory my_project.agent:make_session --agent-id assistant
```

`--factory` uses the `module:attribute` form. The factory follows the msgflux
service contract (`ServiceThread -> AgentSession`), and may also return an
`Agent`, which is wrapped in `AgentSession`. `--runtime-dir` selects the
persistent `service.sqlite3` directory (default `~/.msgflux/runtime`; it is
created or secured as an owner-only directory), and `--cwd` sets the directory
used while importing `--factory`. `--max-line-bytes` bounds accepted stdin
frames, `--max-text-chunk-bytes` and `--max-payload-bytes` bound streamed text
and tool payloads, and `--event-buffer-limit` bounds queued service events per
turn.

A typical Zed `agent_servers` entry looks like:

```json
{
  "agent_servers": {
    "msgflux": {
      "command": "msgflux-acp",
      "args": ["--config", "/home/me/.msgflux/config.toml", "--agent-id", "coding"]
    }
  }
}
```

The CLI reserves stdout exclusively for ACP frames. Before importing msgflux it
duplicates the stdout file descriptor for protocol frames and redirects Python
`sys.stdout` and file descriptor 1 to stderr, so msgflux import-time logging,
`cprint`, and child-process output cannot corrupt the protocol stream;
diagnostics remain on stderr.

### ACP Server Behavior

The server implements the stable ACP v1 baseline:

- `initialize` negotiates `protocolVersion: 1` and advertises text-only prompt
  capabilities (`image`, `audio`, and `embeddedContext` are false), no auth
  methods, and no session-load capability.
- `session/new` requires an absolute existing `cwd` and connects client-supplied
  MCP `stdio` servers (`name`, `command`, `args`, optional `cwd`/`env`) for the
  session; HTTP/SSE MCP transports are rejected because they are not advertised.
- `session/prompt` runs one turn through the shared `AgentService`, streaming
  `session/update` notifications:
  - `agent_message_chunk` for assistant text (split so each frame stays below
    the client-safe chunk limit),
  - `agent_thought_chunk` for reasoning deltas,
  - `tool_call` and `tool_call_update` for tool lifecycle,
  - large tool input/output payloads are bounded.
- `session/cancel` interrupts the active msgflux run and settles the pending
  `session/prompt` with `stopReason: "cancelled"`, including when cancellation
  makes the underlying run fail. Pending permission prompts are answered with
  `cancelled` by the bundled client. Concurrent prompts on one session are
  rejected while a turn is active.
- Prompt content supports baseline `text` and `resource_link` blocks. Image,
  audio, and embedded `resource` blocks are rejected with `-32602`.

### Permissions

By default every tool call asks the ACP client for permission via
`session/request_permission` using a per-session async `before_tool` hook. The
hook is installed on the root Agent and on captured child Agents used by
msgflux subagents, so subagent tool calls are also gated and their updates are
forwarded. Options are `allow_once`, `allow_always`, `reject_once`, and
`reject_always`; `allow_always` and `reject_always` are remembered by tool name
for that ACP session. Unknown, cancelled, or denied outcomes fail closed and do
not execute the tool. Use `--no-permissions` to run tools without prompts.

Native durable `AgentApprovals` pause/resume is not bridged in this first
slice; a run that pauses for native approval is reported as a prompt error.

## Client and Tool

`ACPClient` manages an ACP agent subprocess (or an injected
`JsonRpcConnection`) with concurrent bidirectional JSON-RPC support:

```python
from msgflux_acp import ACPClient


def choose_permission(params):
    # Return a matching optionId, a PermissionOutcome, or None to cancel.
    for option in params.options:
        if option.kind == "allow_once":
            return option.option_id
    return None


async def run_agent():
    async with await ACPClient.connect(
        "my-acp-agent",
        args=["--stdio"],
        permission_handler=choose_permission,
    ) as client:
        session = await client.new_session("/path/to/project")
        chunks = []

        def on_update(_session_id, update):
            if update.get("sessionUpdate") == "agent_message_chunk":
                content = update["content"]
                if content.get("type") == "text":
                    chunks.append(content["text"])

        response = await client.prompt(
            session.session_id,
            "Describe this project.",
            on_update=on_update,
        )
        print(response.stop_reason, "".join(chunks))
```

`ACPClient.connect()` spawns the child, sets up NDJSON framing with a large
line buffer, drains stderr, and completes `initialize`. Call `client.cancel()`
to send `session/cancel`; pending permission handlers for that session receive
a cancelled outcome. Session update callbacks run per session in order and
`prompt()` waits for all earlier updates before returning, while callbacks may
issue other ACP calls on the same client without deadlocking. A spawned
subprocess and an injected `JsonRpcConnection` are both dedicated to the
`ACPClient` and closed by `close()` or the async context manager.

For msgflux Agents, `ACPAgent` is a plain callable tool. Pass `name` when
exposing more than one remote agent in the same `tools` list:

```python
import msgflux as mf
import msgflux.nn as nn
from msgflux_acp import ACPAgent


class Coordinator(nn.Agent):
    model = mf.Model.chat_completion("openai/gpt-4.1-mini")
    tools = [
        ACPAgent(
            "my-acp-agent",
            name="remote_acp_agent",
            cwd="/path/to/project",
            auto_approve=False,
        )
    ]
```

Without an injected `client`, `ACPAgent` starts a fresh ACP client and session
per call and closes both afterward. With an injected `ACPClient`, the tool
serializes calls, reuses one session across calls, does not close the client,
and scopes any explicit `permission_handler`/`auto_approve` policy to its own
prompt turn without mutating the client's global handler. `auto_approve=True`
selects the first offered allow option when no explicit permission handler is
configured; the default client handler cancels permission requests.

## Current Scope

- ACP v1 stable over NDJSON stdin/stdout, with concurrent requests and
  server-to-client permission requests.
- Text and `resource_link` prompts; streamed assistant text, thought chunks,
  tool-call lifecycle, cancellation, and session-scoped permissions.
- Python client and msgflux `ACPAgent` tool wrapper.
- Not included in this first slice: ACP v2 Preview, `session/load`,
  `session/list`, `session/resume`, `session/close`, auth methods, client
  `fs/*` or `terminal/*` handlers, HTTP/SSE MCP transports, image/audio/embedded
  resource prompts, and durable approval pause/resume bridging.
