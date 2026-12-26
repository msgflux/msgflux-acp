"""ACP v1 server bridging msgflux AgentService to stdio editors."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from uuid import uuid4

import msgspec
from msgflux.exceptions import EventBufferOverflowError
from msgflux.nn import Agent
from msgflux.nn.hooks import BeforeTool, Hook
from msgflux.runtime.service import (
    AgentService,
    ServiceBusyError,
    ServiceConflictError,
    ServiceRecoveryRequiredError,
)

from msgflux_acp import __version__
from msgflux_acp.protocols.acp.errors import (
    INTERNAL_ERROR,
    INVALID_PARAMS,
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    RESOURCE_NOT_FOUND,
    ACPError,
    ACPTransportError,
)
from msgflux_acp.protocols.acp.transport import JsonRpcConnection, stdio_streams
from msgflux_acp.protocols.acp.types import (
    ACP_PROTOCOL_VERSION,
    AgentMessageChunk,
    AgentThoughtChunk,
    AudioContentBlock,
    AuthenticateRequest,
    ClientCapabilities,
    ImageContentBlock,
    Implementation,
    InitializeRequest,
    PermissionOption,
    PermissionOptionKind,
    PermissionOutcomeKind,
    PromptResponse,
    RequestPermissionParams,
    RequestPermissionResponse,
    ResourceContentBlock,
    ResourceLinkContentBlock,
    SessionCancelParams,
    SessionNewRequest,
    SessionNewResponse,
    SessionPromptRequest,
    SessionUpdateParams,
    StopReason,
    TextContentBlock,
    ToolCall,
    ToolCallLocation,
    ToolCallStatus,
    ToolCallUpdate,
    ToolCallUpdateData,
    ToolKind,
    wire,
)

logger = logging.getLogger("msgflux_acp")

_ROOT_TERMINAL_EVENTS = frozenset(
    {"run.end", "run.error", "run.interrupted", "run.paused"}
)
_DEFAULT_EVENT_BUFFER_LIMIT = 10_000
_MIN_PAYLOAD_BYTES = 64
_PERMISSION_OPTIONS = (
    PermissionOption(
        "allow_once",
        "Allow once",
        PermissionOptionKind.ALLOW_ONCE,
    ),
    PermissionOption(
        "allow_always",
        "Allow always",
        PermissionOptionKind.ALLOW_ALWAYS,
    ),
    PermissionOption(
        "reject_once",
        "Reject",
        PermissionOptionKind.REJECT_ONCE,
    ),
    PermissionOption(
        "reject_always",
        "Always reject",
        PermissionOptionKind.REJECT_ALWAYS,
    ),
)


def _decode_params(params: dict[str, Any] | None, type_: Any) -> Any:
    try:
        return msgspec.convert(params or {}, type=type_, strict=False)
    except (msgspec.ValidationError, TypeError, ValueError) as error:
        raise ACPError(INVALID_PARAMS, str(error)) from error


def _service_error(error: Exception) -> ACPError:
    if isinstance(error, (ValueError, ServiceConflictError)):
        return ACPError(INVALID_PARAMS, str(error))
    if isinstance(error, (ServiceBusyError, ServiceRecoveryRequiredError)):
        return ACPError(INTERNAL_ERROR, str(error))
    return ACPError(INTERNAL_ERROR, str(error))


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    if isinstance(value, BaseException):
        return str(value)
    try:
        return json.loads(msgspec.json.encode(value))
    except Exception:
        return str(value)


def _bounded_json(value: Any, max_bytes: int) -> Any:
    payload = _jsonable(value)
    encoded = msgspec.json.encode(payload)
    if len(encoded) <= max_bytes:
        return payload
    preview = encoded[:max_bytes].decode("utf-8", "replace")
    return {
        "truncated": True,
        "original_length": len(encoded),
        "preview": preview,
    }


def _result_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return msgspec.json.encode(_jsonable(value)).decode("utf-8", "replace")


def _truncate_text(text: str, max_bytes: int) -> str:
    if len(msgspec.json.encode(text)) - 2 <= max_bytes:
        return text
    marker = "\n… [truncated]"
    budget = max(1, max_bytes - len(msgspec.json.encode(marker)) + 2)
    parts: list[str] = []
    used = 0
    for char in text:
        size = len(msgspec.json.encode(char)) - 2
        if used + size > budget:
            break
        parts.append(char)
        used += size
    return "".join(parts) + marker


def _split_text_chunks(text: str, max_bytes: int) -> list[str]:
    if not text:
        return []
    if len(msgspec.json.encode(text)) - 2 <= max_bytes:
        return [text]
    chunks: list[str] = []
    current: list[str] = []
    current_bytes = 0
    for char in text:
        size = len(msgspec.json.encode(char)) - 2
        if current and current_bytes + size > max_bytes:
            chunks.append("".join(current))
            current = [char]
            current_bytes = size
        else:
            current.append(char)
            current_bytes += size
    if current:
        chunks.append("".join(current))
    return chunks


def _arguments_key(tool_name: str, arguments: Any) -> tuple[str, str]:
    payload = _jsonable(arguments)
    if isinstance(payload, dict):
        try:
            canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        except (TypeError, ValueError):
            canonical = repr(payload)
    else:
        canonical = repr(payload)
    return tool_name, canonical


def _tool_kind(tool_name: str) -> str:
    name = tool_name.lower()
    if any(token in name for token in ("write", "edit", "patch", "replace")):
        return ToolKind.EDIT
    if any(token in name for token in ("delete", "remove")):
        return ToolKind.DELETE
    if any(token in name for token in ("move", "rename")):
        return ToolKind.MOVE
    if any(token in name for token in ("grep", "glob", "search", "find")):
        return ToolKind.SEARCH
    if any(
        token in name
        for token in ("bash", "shell", "exec", "run", "command", "terminal")
    ):
        return ToolKind.EXECUTE
    if any(token in name for token in ("fetch", "http", "web")):
        return ToolKind.FETCH
    if "think" in name:
        return ToolKind.THINK
    if any(token in name for token in ("read", "view", "list", "ls", "open")):
        return ToolKind.READ
    return ToolKind.OTHER


def _tool_locations(arguments: Any) -> list[ToolCallLocation] | None:
    if not isinstance(arguments, Mapping):
        return None
    for key in ("path", "file_path", "filepath", "file", "target"):
        value = arguments.get(key)
        if isinstance(value, str) and value.startswith("/"):
            line = arguments.get("line")
            return [
                ToolCallLocation(
                    path=value,
                    line=line if isinstance(line, int) and line > 0 else None,
                )
            ]
    return None


class _PromptTurn:
    """Cancellation and run identity for one in-flight session/prompt turn."""

    def __init__(self) -> None:
        self.request_id = f"acp{uuid4().hex}"
        self.run_id = f"acp{uuid4().hex}"
        self.cancel_event = asyncio.Event()
        self.cancel_requested = False


def _iter_agent_tree(agent: Agent):
    """Yield an Agent and all child Agents captured by its tool libraries."""
    seen: set[int] = set()
    stack = [agent]
    while stack:
        current = stack.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        library = getattr(current, "tool_library", None)
        if library is None:
            continue
        collections = (
            getattr(library, "library", None),
            getattr(library, "captured_executors", None),
        )
        for collection in collections:
            if collection is None:
                continue
            for item in collection.values():
                impl = getattr(item, "impl", item)
                if isinstance(impl, Agent) and id(impl) not in seen:
                    stack.append(impl)


class _ToolTracker:
    """Track ACP tool-call IDs and emit creation/update notifications."""

    def __init__(self, session: _ACPSession) -> None:
        self._session = session
        self._announced: set[str] = set()
        self._aliases: dict[str, str] = {}
        self._pending_by_key: dict[tuple[str, str], str] = {}

    def reset_turn(self) -> None:
        self._announced.clear()
        self._aliases.clear()
        self._pending_by_key.clear()

    def complete(self, tool_call_id: str, tool_name: str, arguments: Any) -> None:
        key = _arguments_key(tool_name, arguments)
        if self._pending_by_key.get(key) == tool_call_id:
            self._pending_by_key.pop(key, None)

    def _resolve_id(
        self,
        tool_call_id: Any,
        tool_name: str,
        arguments: Any,
    ) -> str:
        key = _arguments_key(tool_name, arguments)
        if isinstance(tool_call_id, str) and tool_call_id:
            if tool_call_id in self._aliases:
                return self._aliases[tool_call_id]
            if tool_call_id in self._announced:
                return tool_call_id
            pending = self._pending_by_key.pop(key, None)
            if pending is not None:
                self._aliases[tool_call_id] = pending
                return pending
            return tool_call_id
        pending = self._pending_by_key.get(key)
        if pending is not None:
            return pending
        generated = f"tool_{uuid4().hex}"
        self._pending_by_key[key] = generated
        return generated

    async def announce(
        self,
        tool_call_id: Any,
        tool_name: str,
        arguments: Any,
        *,
        status: str = ToolCallStatus.PENDING,
    ) -> str:
        acp_id = self._resolve_id(tool_call_id, tool_name, arguments)
        if isinstance(tool_call_id, str) and tool_call_id:
            self._aliases[tool_call_id] = acp_id
        if acp_id in self._announced:
            return acp_id
        title = tool_name.replace("_", " ").strip().title() or "Tool call"
        update = ToolCall(
            tool_call_id=acp_id,
            title=title,
            name=tool_name,
            kind=_tool_kind(tool_name),
            status=status,
            locations=_tool_locations(arguments),
            raw_input=self._session.server._bounded(arguments),
            session_update="tool_call",
        )
        await self._session.send_update(update)
        self._announced.add(acp_id)
        return acp_id

    async def update(
        self,
        tool_call_id: str,
        **fields: Any,
    ) -> None:
        update = ToolCallUpdate(
            tool_call_id=tool_call_id,
            session_update="tool_call_update",
            **fields,
        )
        await self._session.send_update(update)


class _ACPSession:
    def __init__(
        self,
        server: ACPAgentServer,
        session_id: str,
        cwd: str,
        lease: Any,
    ) -> None:
        self.server = server
        self.session_id = session_id
        self.thread_id = session_id
        self.cwd = cwd
        self.lease = lease
        self.hook_handles: list[Any] = []
        self.mcp_servers_installed = False
        self.mcp_clients: list[Any] = []
        self.mcp_tool_names: list[str] = []
        self.mcp_namespaces: list[str] = []
        self.tracker = _ToolTracker(self)
        self.cancel_event = asyncio.Event()
        self.active_turn: _PromptTurn | None = None
        self.active_run_id: str | None = None
        self.active_request_id: str | None = None
        self.permission_cache: dict[str, str] = {}
        self.current_message_id: str | None = None
        self.current_message_open = False
        self.thought_message_id: str | None = None
        self.message_buffers: dict[str, list[str]] = {}

    async def send_update(self, update: Any) -> None:
        await self.server._send_session_update(self, update)


class ACPAgentServer:
    """ACP v1 agent server backed by an in-process msgflux AgentService."""

    def __init__(
        self,
        service: AgentService,
        *,
        agent_id: str | None = None,
        agent_info: Implementation | None = None,
        request_permissions: bool = True,
        max_text_chunk_bytes: int = 48 * 1024,
        max_payload_bytes: int = 16 * 1024,
        event_buffer_limit: int | None = _DEFAULT_EVENT_BUFFER_LIMIT,
    ) -> None:
        if not isinstance(service, AgentService):
            raise TypeError("`service` must be an AgentService")
        selected_agent = agent_id if agent_id is not None else service.default_agent
        if not selected_agent:
            raise ValueError("ACP server requires `agent_id` or a default agent")
        if selected_agent not in service.agents():
            raise ValueError(f"Unknown Agent {selected_agent!r} for ACP server")
        if not isinstance(request_permissions, bool):
            raise TypeError("`request_permissions` must be a boolean")
        if (
            isinstance(max_text_chunk_bytes, bool)
            or not isinstance(max_text_chunk_bytes, int)
            or max_text_chunk_bytes < _MIN_PAYLOAD_BYTES
        ):
            raise ValueError(
                f"`max_text_chunk_bytes` must be an integer >= {_MIN_PAYLOAD_BYTES}"
            )
        if (
            isinstance(max_payload_bytes, bool)
            or not isinstance(max_payload_bytes, int)
            or max_payload_bytes < _MIN_PAYLOAD_BYTES
        ):
            raise ValueError(
                f"`max_payload_bytes` must be an integer >= {_MIN_PAYLOAD_BYTES}"
            )
        if event_buffer_limit is not None and (
            isinstance(event_buffer_limit, bool)
            or not isinstance(event_buffer_limit, int)
            or event_buffer_limit <= 0
        ):
            raise ValueError("`event_buffer_limit` must be a positive integer or None")
        self.service = service
        self.agent_id = selected_agent
        self.agent_info = agent_info or Implementation(
            name="msgflux-acp",
            title="msgflux ACP",
            version=__version__,
        )
        self.request_permissions = request_permissions
        self.max_text_chunk_bytes = max_text_chunk_bytes
        self.max_payload_bytes = max_payload_bytes
        self.event_buffer_limit = event_buffer_limit
        self._connection: JsonRpcConnection | None = None
        self._initialized = False
        self._client_capabilities = ClientCapabilities()
        self._client_info: Implementation | None = None
        self._sessions: dict[str, _ACPSession] = {}
        self._active_prompt_tasks: set[asyncio.Task[Any]] = set()

    def attach(self, connection: JsonRpcConnection) -> None:
        """Bind an ACP connection and install server handlers."""
        self._connection = connection
        connection.set_handlers(
            on_request=self._handle_request,
            on_notification=self._handle_notification,
        )

    async def serve(self, connection: JsonRpcConnection) -> None:
        """Run the connection until EOF and close server sessions."""
        self.attach(connection)
        await connection.start()
        try:
            await connection.wait_closed()
        finally:
            try:
                await self.aclose()
            finally:
                await connection.aclose()

    async def aclose(self) -> None:  # noqa: C901
        """Interrupt active runs, then release hooks and session leases."""
        sessions = tuple(self._sessions.values())
        self._sessions.clear()
        for session in sessions:
            turn = session.active_turn
            if turn is not None:
                turn.cancel_requested = True
                turn.cancel_event.set()
            session.cancel_event.set()
            if session.active_run_id is not None:
                try:
                    await self.service.interrupt(
                        session.thread_id,
                        session.active_run_id,
                    )
                except Exception:
                    logger.debug("ACP session interrupt on close failed", exc_info=True)
        current = asyncio.current_task()
        tasks = [
            task
            for task in self._active_prompt_tasks
            if task is not current and not task.done()
        ]
        if tasks:
            _done, pending = await asyncio.wait(tasks, timeout=5.0)
            for task in pending:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        for session in sessions:
            for handle in session.hook_handles:
                handle.remove()
            session.hook_handles.clear()
            try:
                await self._cleanup_mcp_servers(session)
            except Exception:
                logger.debug("ACP MCP close failed", exc_info=True)
            try:
                await session.lease.aclose()
            except Exception:
                logger.debug("ACP session lease close failed", exc_info=True)
            try:
                await self.service.release_session(session.thread_id)
            except Exception:
                logger.debug("ACP session release failed", exc_info=True)
        self._connection = None

    def _bounded(self, value: Any) -> Any:
        return _bounded_json(value, self.max_payload_bytes)

    async def _send_session_update(self, session: _ACPSession, update: Any) -> None:
        connection = self._connection
        if connection is None or connection.closed:
            return
        await connection.notify(
            "session/update",
            SessionUpdateParams(
                session_id=session.session_id,
                update=wire(update),
            ),
        )

    async def _emit_text(
        self,
        session: _ACPSession,
        text: str,
        *,
        message_id: str,
        thought: bool = False,
    ) -> None:
        for chunk in _split_text_chunks(text, self.max_text_chunk_bytes):
            content = TextContentBlock(text=chunk)
            update = (
                AgentThoughtChunk(
                    content=content,
                    message_id=message_id,
                    session_update="agent_thought_chunk",
                )
                if thought
                else AgentMessageChunk(
                    content=content,
                    message_id=message_id,
                    session_update="agent_message_chunk",
                )
            )
            await session.send_update(update)

    async def _handle_notification(
        self,
        method: str,
        params: dict[str, Any] | None,
    ) -> None:
        if method != "session/cancel":
            return
        try:
            decoded = _decode_params(params, SessionCancelParams)
        except ACPError:
            logger.debug("Ignoring invalid session/cancel notification")
            return
        session = self._sessions.get(decoded.session_id)
        if session is None:
            return
        turn = session.active_turn
        if turn is None:
            return
        turn.cancel_requested = True
        turn.cancel_event.set()
        session.cancel_event = turn.cancel_event
        try:
            await self.service.interrupt(session.thread_id, turn.run_id)
        except Exception:
            logger.debug("ACP session cancel interrupt failed", exc_info=True)

    async def _handle_request(
        self,
        method: str,
        params: dict[str, Any] | None,
    ) -> Any:
        if not self._initialized and method != "initialize":
            raise ACPError(INVALID_REQUEST, "ACP connection is not initialized")
        handlers = {
            "initialize": self._initialize,
            "authenticate": self._authenticate,
            "session/new": self._session_new,
            "session/prompt": self._session_prompt,
        }
        handler = handlers.get(method)
        if handler is None:
            raise ACPError(METHOD_NOT_FOUND, f"Unknown method {method!r}")
        return await handler(params)

    async def _initialize(self, params: dict[str, Any] | None) -> dict[str, Any]:
        request = _decode_params(params, InitializeRequest)
        self._initialized = True
        self._client_capabilities = request.client_capabilities or ClientCapabilities()
        self._client_info = request.client_info
        return {
            "protocolVersion": ACP_PROTOCOL_VERSION,
            "agentCapabilities": {
                "loadSession": False,
                "promptCapabilities": {
                    "image": False,
                    "audio": False,
                    "embeddedContext": False,
                },
                "mcpCapabilities": {"http": False, "sse": False},
            },
            "authMethods": [],
            "agentInfo": wire(self.agent_info),
        }

    async def _authenticate(self, params: dict[str, Any] | None) -> dict[str, Any]:
        request = _decode_params(params, AuthenticateRequest)
        raise ACPError(
            INVALID_PARAMS,
            f"Unknown authentication method {request.method_id!r}",
        )

    async def _session_new(
        self,
        params: dict[str, Any] | None,
    ) -> SessionNewResponse:
        request = _decode_params(params, SessionNewRequest)
        mcp_configs = self._parse_mcp_servers(request.mcp_servers)
        cwd = Path(request.cwd)
        if not cwd.is_absolute() or not cwd.is_dir():
            raise ACPError(
                INVALID_PARAMS,
                "`cwd` must be an absolute existing directory",
            )
        session_id = f"sess_{uuid4().hex}"
        try:
            thread = await self.service.open_thread(
                self.agent_id,
                thread_id=session_id,
                cwd=str(cwd),
                interactive=True,
            )
            lease = await self.service.acquire_session(session_id)
        except Exception as error:
            mapped = _service_error(error)
            raise mapped from error
        session = _ACPSession(
            self,
            session_id,
            cwd=thread.cwd or str(cwd),
            lease=lease,
        )
        try:
            if self.request_permissions:
                handler = self._make_before_tool_hook(session)
                for agent in _iter_agent_tree(lease.session.agent):
                    handle = agent.register_lifecycle_hook(
                        "before_tool",
                        Hook(event="before_tool", handler=handler),
                    )
                    session.hook_handles.append(handle)
            if mcp_configs:
                await self._install_mcp_servers(session, mcp_configs)
        except BaseException:
            try:
                await self._cleanup_mcp_servers(session)
            except Exception:
                logger.debug("ACP MCP cleanup failed", exc_info=True)
            for handle in session.hook_handles:
                handle.remove()
            session.hook_handles.clear()
            await lease.aclose()
            try:
                await self.service.delete_thread(session_id)
            except Exception:
                logger.debug("ACP failed-session cleanup failed", exc_info=True)
            raise
        self._sessions[session_id] = session
        return SessionNewResponse(session_id=session_id)

    @staticmethod
    def _parse_mcp_servers(  # noqa: C901
        entries: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        configs: list[dict[str, Any]] = []
        names: set[str] = set()
        for entry in entries:
            if not isinstance(entry, Mapping):
                raise ACPError(
                    INVALID_PARAMS, "Each MCP server entry must be an object"
                )
            name = entry.get("name")
            if not isinstance(name, str) or not name.strip():
                raise ACPError(
                    INVALID_PARAMS,
                    "Each MCP server entry requires a non-empty string `name`",
                )
            if name in names:
                raise ACPError(
                    INVALID_PARAMS,
                    f"Duplicate MCP server name {name!r}",
                )
            names.add(name)
            server_type = entry.get("type")
            if server_type not in (None, "stdio"):
                if server_type in {"http", "sse"}:
                    raise ACPError(
                        INVALID_PARAMS,
                        f"MCP transport {server_type!r} is not supported; "
                        "only stdio is supported",
                    )
                raise ACPError(
                    INVALID_PARAMS,
                    f"Unknown MCP server type {server_type!r}",
                )
            command = entry.get("command")
            if not isinstance(command, str) or not command.strip():
                raise ACPError(
                    INVALID_PARAMS,
                    f"MCP server {name!r} requires a non-empty string `command`",
                )
            args = entry.get("args", [])
            if args is None:
                args = []
            if not isinstance(args, list) or not all(
                isinstance(item, str) for item in args
            ):
                raise ACPError(
                    INVALID_PARAMS,
                    f"MCP server {name!r} `args` must be a list of strings",
                )
            config: dict[str, Any] = {
                "name": name,
                "transport": "stdio",
                "command": command,
                "args": list(args),
            }
            cwd = entry.get("cwd")
            if cwd is not None:
                if not isinstance(cwd, str) or not cwd:
                    raise ACPError(
                        INVALID_PARAMS,
                        f"MCP server {name!r} `cwd` must be a non-empty string",
                    )
                config["cwd"] = cwd
            raw_env = entry.get("env")
            env: dict[str, str] = {}
            if isinstance(raw_env, Mapping):
                for key, value in raw_env.items():
                    if not isinstance(key, str) or not isinstance(value, str):
                        raise ACPError(
                            INVALID_PARAMS,
                            f"MCP server {name!r} env must map strings to strings",
                        )
                    env[key] = value
            elif raw_env is not None:
                if not isinstance(raw_env, list):
                    raise ACPError(
                        INVALID_PARAMS,
                        f"MCP server {name!r} `env` must be a list of name/value pairs",
                    )
                for item in raw_env:
                    if (
                        not isinstance(item, Mapping)
                        or not isinstance(item.get("name"), str)
                        or not isinstance(item.get("value"), str)
                    ):
                        raise ACPError(
                            INVALID_PARAMS,
                            f"MCP server {name!r} env entries need string name/value",
                        )
                    env[item["name"]] = item["value"]
            if env:
                config["env"] = {**os.environ, **env}
            configs.append(config)
        return configs

    async def _install_mcp_servers(  # noqa: C901
        self,
        session: _ACPSession,
        configs: list[dict[str, Any]],
    ) -> None:
        from msgflux.protocols.mcp import MCPClient  # noqa: PLC0415

        library = session.lease.session.agent.tool_library
        existing_names = set(library.mcp_clients) | set(session.mcp_namespaces)
        for config in configs:
            if config["name"] in existing_names:
                raise ACPError(
                    INVALID_PARAMS,
                    f"MCP server name {config['name']!r} is already configured",
                )
        created_clients: list[Any] = []
        added_tools: list[str] = []
        namespaces: list[str] = []
        try:
            for config in configs:
                client = MCPClient.from_stdio(
                    command=config["command"],
                    args=config.get("args"),
                    cwd=config.get("cwd"),
                    env=config.get("env"),
                )
                await client.connect()
                created_clients.append(client)
                tools = await client.list_tools(use_cache=False)
                for tool_info in tools:
                    tool = library.create_mcp_tool(
                        name=tool_info.name,
                        mcp_client=client,
                        mcp_tool_info=tool_info,
                        namespace=config["name"],
                        config={},
                    )
                    added_tools.append(library.add(tool))
                namespaces.append(config["name"])
        except BaseException as error:
            for tool_name in reversed(added_tools):
                try:
                    library.remove(tool_name)
                except Exception:
                    logger.debug("ACP MCP rollback tool removal failed", exc_info=True)
            for client in reversed(created_clients):
                try:
                    await client.disconnect()
                except Exception:
                    logger.debug("ACP MCP rollback disconnect failed", exc_info=True)
            if isinstance(error, ACPError):
                raise
            raise ACPError(
                INTERNAL_ERROR,
                f"Failed to connect MCP server: {error}",
            ) from error
        session.mcp_clients.extend(created_clients)
        session.mcp_tool_names.extend(added_tools)
        session.mcp_namespaces.extend(namespaces)
        session.mcp_servers_installed = True

    async def _cleanup_mcp_servers(self, session: _ACPSession) -> None:
        if not session.mcp_servers_installed:
            return
        library = session.lease.session.agent.tool_library
        for tool_name in reversed(session.mcp_tool_names):
            try:
                library.remove(tool_name)
            except Exception:
                logger.debug("ACP MCP tool removal failed", exc_info=True)
        for client in reversed(session.mcp_clients):
            try:
                await client.disconnect()
            except Exception:
                logger.debug("ACP MCP client disconnect failed", exc_info=True)
        session.mcp_clients.clear()
        session.mcp_tool_names.clear()
        session.mcp_namespaces.clear()
        session.mcp_servers_installed = False

    def _flatten_prompt(self, request: SessionPromptRequest) -> str:
        parts: list[str] = []
        for block in request.prompt:
            if isinstance(block, TextContentBlock):
                parts.append(block.text)
            elif isinstance(block, ResourceLinkContentBlock):
                label = block.title or block.name
                parts.append(f"[{label}]({block.uri})")
            elif isinstance(
                block,
                (AudioContentBlock, ImageContentBlock, ResourceContentBlock),
            ):
                if isinstance(block, AudioContentBlock):
                    kind = "audio"
                elif isinstance(block, ResourceContentBlock):
                    kind = "resource"
                else:
                    kind = "image"
                raise ACPError(
                    INVALID_PARAMS,
                    f"Prompt content type {kind!r} is not supported",
                )
            else:
                raise ACPError(
                    INVALID_PARAMS,
                    "Unsupported prompt content block",
                )
        text = "".join(part for part in parts if part)
        if not text:
            raise ACPError(INVALID_PARAMS, "Prompt must contain text")
        return text

    async def _session_prompt(self, params: dict[str, Any] | None) -> PromptResponse:
        request = _decode_params(params, SessionPromptRequest)
        session = self._sessions.get(request.session_id)
        if session is None:
            raise ACPError(
                RESOURCE_NOT_FOUND,
                f"Unknown ACP session {request.session_id!r}",
                data={"sessionId": request.session_id},
            )
        if session.active_turn is not None:
            raise ACPError(
                INVALID_REQUEST,
                f"Session {request.session_id!r} already has an active prompt",
            )
        text = self._flatten_prompt(request)
        turn = _PromptTurn()
        session.active_turn = turn
        session.cancel_event = turn.cancel_event
        task = asyncio.current_task()
        if task is not None:
            self._active_prompt_tasks.add(task)
        try:
            return await self._run_prompt(session, text, turn)
        finally:
            if task is not None:
                self._active_prompt_tasks.discard(task)
            if session.active_turn is turn:
                session.active_turn = None
                session.cancel_event = asyncio.Event()

    async def _run_prompt(  # noqa: C901
        self,
        session: _ACPSession,
        prompt: str,
        turn: _PromptTurn,
    ) -> PromptResponse:
        session.active_request_id = turn.request_id
        session.active_run_id = turn.run_id
        session.current_message_id = None
        session.current_message_open = False
        session.thought_message_id = None
        session.message_buffers = {}
        session.tracker.reset_turn()
        settled = None
        try:
            async with self.service.watch(
                session.thread_id,
                event_buffer_limit=self.event_buffer_limit,
            ) as watcher:
                watcher.release_snapshot()
                try:
                    receipt = await self.service.prompt(
                        session.thread_id,
                        prompt,
                        request_id=turn.request_id,
                        run_id=turn.run_id,
                    )
                except Exception as error:
                    raise _service_error(error) from error
                session.active_run_id = receipt.run_id
                if turn.cancel_requested:
                    await self.service.interrupt(
                        session.thread_id,
                        receipt.run_id,
                    )
                await self._consume_events(session, watcher, receipt.run_id)
            try:
                settled = await self.service.wait(session.thread_id, turn.request_id)
            except Exception as error:
                if turn.cancel_requested:
                    return PromptResponse(stop_reason=StopReason.CANCELLED)
                raise _service_error(error) from error
            if turn.cancel_requested:
                return PromptResponse(stop_reason=StopReason.CANCELLED)
            if settled.status == "completed":
                return PromptResponse(stop_reason=StopReason.END_TURN)
            if settled.status == "interrupted":
                return PromptResponse(stop_reason=StopReason.CANCELLED)
            if settled.status == "failed":
                raise ACPError(INTERNAL_ERROR, settled.error or "Agent run failed")
            if settled.status == "paused":
                raise ACPError(
                    INTERNAL_ERROR,
                    "Agent run paused awaiting approval; interactive approval "
                    "bridging is not enabled for this run",
                )
            return PromptResponse(stop_reason=StopReason.END_TURN)
        except asyncio.CancelledError:
            raise
        except EventBufferOverflowError as error:
            if turn.cancel_requested:
                return PromptResponse(stop_reason=StopReason.CANCELLED)
            raise ACPError(
                INTERNAL_ERROR,
                "ACP event buffer overflowed while observing the run",
            ) from error
        except ACPError:
            if turn.cancel_requested:
                return PromptResponse(stop_reason=StopReason.CANCELLED)
            raise
        except Exception as error:
            if turn.cancel_requested:
                return PromptResponse(stop_reason=StopReason.CANCELLED)
            if isinstance(
                error,
                (
                    ValueError,
                    ServiceConflictError,
                    ServiceBusyError,
                    ServiceRecoveryRequiredError,
                ),
            ):
                raise _service_error(error) from error
            logger.exception("ACP prompt failed")
            raise ACPError(INTERNAL_ERROR, "Internal error") from error
        finally:
            if settled is None:
                try:
                    await asyncio.shield(
                        self.service.interrupt(session.thread_id, turn.run_id)
                    )
                except Exception:
                    logger.debug("ACP prompt cleanup interrupt failed", exc_info=True)
            session.active_request_id = None
            session.active_run_id = None

    async def _consume_events(
        self,
        session: _ACPSession,
        watcher: Any,
        root_run_id: str,
    ) -> None:
        active_runs = {root_run_id}
        async for event in watcher:
            data = event.data or {}
            if event.type == "run.start":
                event_run_id = event.run_id
                root = data.get("root_run_id")
                parent = data.get("parent_run_id")
                if (
                    root_run_id in (event_run_id, root) or parent in active_runs
                ) and event_run_id:
                    active_runs.add(event_run_id)
                continue
            if event.run_id not in active_runs:
                continue
            await self._map_event(session, event)
            if (
                event.run_id == root_run_id
                and len(event.source_path) == 1
                and event.type in _ROOT_TERMINAL_EVENTS
            ):
                break

    async def _map_event(self, session: _ACPSession, event: Any) -> None:  # noqa: C901
        data = event.data or {}
        if event.type in {"model.request", "turn.start"}:
            session.thought_message_id = None
            return
        if event.type == "message.start":
            message_id = data.get("message_id") or f"msg_{uuid4().hex}"
            session.current_message_id = message_id
            session.current_message_open = True
            session.message_buffers[message_id] = []
            return
        if event.type in {"message.delta", "commentary.delta"}:
            delta = data.get("delta")
            if not isinstance(delta, str) or not delta:
                return
            message_id = data.get("message_id")
            if not message_id and session.current_message_open:
                message_id = session.current_message_id
            if not message_id:
                message_id = f"msg_{uuid4().hex}"
                session.current_message_id = message_id
                session.current_message_open = True
                session.message_buffers[message_id] = []
            session.message_buffers.setdefault(message_id, []).append(delta)
            await self._emit_text(
                session,
                delta,
                message_id=message_id,
            )
            return
        if event.type == "message.end":
            await self._map_message_end(session, data)
            return
        if event.type in {"reasoning.delta", "reasoning_summary.delta"}:
            delta = data.get("delta")
            if isinstance(delta, str) and delta:
                if session.thought_message_id is None:
                    session.thought_message_id = f"thought_{uuid4().hex}"
                await self._emit_text(
                    session,
                    delta,
                    message_id=session.thought_message_id,
                    thought=True,
                )
            return
        if event.type == "tool.start":
            await self._map_tool_start(session, data)
        elif event.type == "tool.end":
            await self._map_tool_end(session, data)
        elif event.type in {"tool.blocked", "tool.permission_denied"}:
            await self._map_tool_blocked(session, data)

    async def _map_message_end(
        self,
        session: _ACPSession,
        data: Mapping[str, Any],
    ) -> None:
        content = data.get("content")
        message_id = data.get("message_id") or session.current_message_id
        if not message_id:
            message_id = f"msg_{uuid4().hex}"
            session.current_message_id = message_id
        if isinstance(content, str):
            parts = session.message_buffers.get(message_id)
            accumulated = "".join(parts) if parts is not None else ""
            if not accumulated:
                session.message_buffers[message_id] = [content]
                await self._emit_text(session, content, message_id=message_id)
            elif content.startswith(accumulated) and len(content) > len(accumulated):
                remainder = content[len(accumulated) :]
                session.message_buffers[message_id] = [content]
                await self._emit_text(session, remainder, message_id=message_id)
            elif content != accumulated:
                logger.debug(
                    "ACP final message content differed from streamed deltas; "
                    "emitting replacement content"
                )
                replacement_id = f"msg_{uuid4().hex}"
                session.message_buffers[replacement_id] = [content]
                await self._emit_text(session, content, message_id=replacement_id)
        if message_id == session.current_message_id:
            session.current_message_id = None
            session.current_message_open = False

    async def _map_tool_start(
        self,
        session: _ACPSession,
        data: Mapping[str, Any],
    ) -> None:
        tool_name = str(data.get("tool_name") or "tool")
        tool_call_id = await session.tracker.announce(
            data.get("tool_call_id"),
            tool_name,
            data.get("arguments") or {},
            status=ToolCallStatus.PENDING,
        )
        await session.tracker.update(
            tool_call_id,
            status=ToolCallStatus.IN_PROGRESS,
        )

    async def _map_tool_end(
        self,
        session: _ACPSession,
        data: Mapping[str, Any],
    ) -> None:
        tool_name = str(data.get("tool_name") or "tool")
        tool_call_id = await session.tracker.announce(
            data.get("tool_call_id"),
            tool_name,
            data.get("arguments") or {},
            status=ToolCallStatus.IN_PROGRESS,
        )
        error = data.get("error")
        result = data.get("result")
        if error is not None:
            text = _truncate_text(str(error), self.max_payload_bytes)
            status = ToolCallStatus.FAILED
        else:
            text = _truncate_text(_result_text(result), self.max_payload_bytes)
            status = ToolCallStatus.COMPLETED
        content = []
        if text:
            content.append(
                {
                    "type": "content",
                    "content": {"type": "text", "text": text},
                }
            )
        await session.tracker.update(
            tool_call_id,
            status=status,
            content=content or None,
            raw_output=self._bounded(result) if error is None else None,
        )
        session.tracker.complete(
            tool_call_id,
            tool_name,
            data.get("arguments") or {},
        )

    async def _map_tool_blocked(
        self,
        session: _ACPSession,
        data: Mapping[str, Any],
    ) -> None:
        tool_name = str(data.get("tool_name") or "tool")
        tool_call_id = await session.tracker.announce(
            data.get("tool_call_id"),
            tool_name,
            data.get("arguments") or {},
            status=ToolCallStatus.PENDING,
        )
        reason = data.get("reason") or data.get("error") or data.get("code")
        text = _truncate_text(
            str(reason or "Tool call blocked"), self.max_payload_bytes
        )
        await session.tracker.update(
            tool_call_id,
            status=ToolCallStatus.FAILED,
            content=[
                {
                    "type": "content",
                    "content": {"type": "text", "text": text},
                }
            ],
        )
        session.tracker.complete(
            tool_call_id,
            tool_name,
            data.get("arguments") or {},
        )

    def _make_before_tool_hook(self, session: _ACPSession):
        async def before_tool(event: BeforeTool) -> BeforeTool | None:
            if not self.request_permissions:
                return None
            cached = session.permission_cache.get(event.tool_name)
            if cached == "allow":
                return None
            if cached == "reject":
                return msgspec.structs.replace(
                    event,
                    block=f"Permission denied for tool {event.tool_name!r}",
                )
            turn = session.active_turn
            cancel_event = (
                turn.cancel_event if turn is not None else session.cancel_event
            )
            if cancel_event.is_set():
                return msgspec.structs.replace(
                    event,
                    block="Permission cancelled",
                )
            tool_call_id = await session.tracker.announce(
                event.tool_call_id,
                event.tool_name,
                event.arguments,
                status=ToolCallStatus.PENDING,
            )
            try:
                allowed, reason = await self._request_permission(
                    session,
                    tool_call_id,
                    event.tool_name,
                    event.arguments,
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("ACP permission bridge failed")
                return msgspec.structs.replace(
                    event,
                    block=f"Permission request failed for tool {event.tool_name!r}",
                )
            if allowed:
                return None
            return msgspec.structs.replace(event, block=reason or "Permission denied")

        return before_tool

    async def _request_permission(  # noqa: C901
        self,
        session: _ACPSession,
        tool_call_id: str,
        tool_name: str,
        arguments: Any,
    ) -> tuple[bool, str | None]:
        connection = self._connection
        if connection is None:
            return False, "ACP connection is unavailable"
        params = RequestPermissionParams(
            session_id=session.session_id,
            tool_call=ToolCallUpdateData(
                tool_call_id=tool_call_id,
                title=tool_name.replace("_", " ").strip().title() or "Tool call",
                name=tool_name,
                kind=_tool_kind(tool_name),
                status=ToolCallStatus.PENDING,
                raw_input=self._bounded(arguments),
            ),
            options=list(_PERMISSION_OPTIONS),
        )
        turn = session.active_turn
        cancel_event = turn.cancel_event if turn is not None else session.cancel_event
        request_task = asyncio.create_task(
            connection.request("session/request_permission", wire(params))
        )
        cancel_task = asyncio.create_task(cancel_event.wait())
        try:
            done, _ = await asyncio.wait(
                {request_task, cancel_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if cancel_event.is_set() or request_task not in done:
                return False, "Permission cancelled"
            try:
                result = request_task.result()
            except (ACPError, ACPTransportError) as error:
                return False, f"Permission request failed: {error}"
            try:
                response = msgspec.convert(
                    result,
                    type=RequestPermissionResponse,
                    strict=False,
                )
            except (msgspec.ValidationError, TypeError, ValueError):
                return False, "Permission denied"
            outcome = response.outcome
            if outcome.outcome == PermissionOutcomeKind.CANCELLED:
                return False, "Permission cancelled"
            if (
                outcome.outcome != PermissionOutcomeKind.SELECTED
                or not outcome.option_id
            ):
                return False, "Permission denied"
            selected = next(
                (
                    option
                    for option in _PERMISSION_OPTIONS
                    if option.option_id == outcome.option_id
                ),
                None,
            )
            if selected is None:
                return False, "Permission denied"
            if selected.kind in (
                PermissionOptionKind.ALLOW_ONCE,
                PermissionOptionKind.ALLOW_ALWAYS,
            ):
                if selected.kind == PermissionOptionKind.ALLOW_ALWAYS:
                    session.permission_cache[tool_name] = "allow"
                return True, None
            if selected.kind == PermissionOptionKind.REJECT_ALWAYS:
                session.permission_cache[tool_name] = "reject"
            return False, f"Permission denied for tool {tool_name!r}"
        finally:
            for task in (request_task, cancel_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(
                request_task,
                cancel_task,
                return_exceptions=True,
            )


async def serve_stdio(
    service: AgentService,
    *,
    agent_id: str | None = None,
    agent_info: Implementation | None = None,
    request_permissions: bool = True,
    max_text_chunk_bytes: int = 48 * 1024,
    max_payload_bytes: int = 16 * 1024,
    max_line_bytes: int = 4 * 1024 * 1024,
    event_buffer_limit: int | None = _DEFAULT_EVENT_BUFFER_LIMIT,
    input_stream: Any = None,
    output_stream: Any = None,
) -> None:
    """Serve one AgentService over ACP v1 NDJSON stdio."""
    reader, writer = stdio_streams(
        input_stream=input_stream,
        output_stream=output_stream,
        max_line_bytes=max_line_bytes,
    )
    connection = JsonRpcConnection(reader, writer)
    server = ACPAgentServer(
        service,
        agent_id=agent_id,
        agent_info=agent_info,
        request_permissions=request_permissions,
        max_text_chunk_bytes=max_text_chunk_bytes,
        max_payload_bytes=max_payload_bytes,
        event_buffer_limit=event_buffer_limit,
    )
    await server.serve(connection)


__all__ = ["ACPAgentServer", "serve_stdio"]
