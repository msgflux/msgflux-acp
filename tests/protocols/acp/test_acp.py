"""End-to-end and unit tests for the msgflux ACP server and client."""

from __future__ import annotations

import asyncio
import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import msgspec
import pytest
from msgflux.data.stores import InMemoryCheckpointStore
from msgflux.models.response import ModelResponse
from msgflux.models.tool_call_agg import ToolCallAggregator
from msgflux.nn import Agent
from msgflux.runtime.context import get_execution_context
from msgflux.runtime.service import AgentService, AgentSession, SQLiteServiceStore
from msgflux.tools.builtin import AgentTool

from msgflux_acp import (
    ACPAgent,
    ACPAgentServer,
    ACPClient,
    ACPError,
    ACPRequestError,
    ACPTransportError,
)
from msgflux_acp.protocols.acp.codec import (
    decode_message,
    parse_rpc_response,
    rpc_error,
)
from msgflux_acp.protocols.acp.errors import (
    INVALID_PARAMS,
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    PARSE_ERROR,
    RESOURCE_NOT_FOUND,
)
from msgflux_acp.protocols.acp.server import _split_text_chunks
from msgflux_acp.protocols.acp.transport import JsonRpcConnection, ThreadedLineReader
from msgflux_acp.protocols.acp.types import (
    ContentBlock,
    ImageContentBlock,
    PermissionOptionKind,
    PermissionOutcome,
    PermissionOutcomeKind,
    ResourceLinkContentBlock,
    TextContentBlock,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]


class _QueueReader:
    def __init__(self, queue: asyncio.Queue[bytes]) -> None:
        self._queue = queue

    async def readline(self) -> bytes:
        return await self._queue.get()


class _QueueWriter:
    def __init__(self, queue: asyncio.Queue[bytes]) -> None:
        self._queue = queue

    def write(self, data: bytes) -> None:
        self._queue.put_nowait(data)

    async def drain(self) -> None:
        await asyncio.sleep(0)


def _response(text: str = "hello from agent") -> ModelResponse:
    response = ModelResponse()
    response.set_response_type("text_generation")
    response.add(text)
    response.reasoning = None
    return response


def _tool_response(
    tool_name: str,
    arguments: dict,
    *,
    call_id: str = "call_1",
) -> ModelResponse:
    tool_calls = ToolCallAggregator()
    tool_calls.process(0, call_id, tool_name, json.dumps(arguments))
    response = ModelResponse()
    response.set_response_type("tool_call")
    response.add(tool_calls)
    return response


def _agent(
    text: str = "hello from agent",
    *,
    tools: list | None = None,
    side_effect=None,
) -> Agent:
    model = Mock()
    model.model_type = "chat_completion"
    agent = Agent(
        name="main",
        model=model,
        tools=tools,
        config={"stream": True},
        checkpoint_store=InMemoryCheckpointStore(),
    )
    if side_effect is not None:
        agent.generator.aforward = AsyncMock(side_effect=side_effect)
    else:
        agent.generator.aforward = AsyncMock(return_value=_response(text))
    return agent


def cli_session(_thread):
    return AgentSession(_agent("hello from cli"))


@asynccontextmanager
async def _harness(
    agent_factory=None,
    *,
    server_kwargs=None,
    client_kwargs=None,
    agent_text="hello from agent",
):
    service = AgentService(store=SQLiteServiceStore(), default_agent="main")
    if agent_factory is None:

        def agent_factory(_thread):
            return AgentSession(_agent(agent_text))

    service.register("main", agent_factory)
    client_to_server: asyncio.Queue[bytes] = asyncio.Queue()
    server_to_client: asyncio.Queue[bytes] = asyncio.Queue()
    server_connection = JsonRpcConnection(
        _QueueReader(client_to_server),
        _QueueWriter(server_to_client),
    )
    client_connection = JsonRpcConnection(
        _QueueReader(server_to_client),
        _QueueWriter(client_to_server),
    )
    server = ACPAgentServer(service, **(server_kwargs or {}))
    server.attach(server_connection)
    await server_connection.start()
    client = ACPClient(connection=client_connection, **(client_kwargs or {}))
    await client.start()
    try:
        yield service, client, server, server_connection
    finally:
        await client.close()
        await server.aclose()
        await server_connection.aclose()
        await service.aclose()
        service.store.close()


def test_codec_validation_and_chunking():
    with pytest.raises(ACPError) as parse:
        decode_message(b"{bad json")
    assert parse.value.code == PARSE_ERROR
    with pytest.raises(ACPError) as batch:
        decode_message(b"[]")
    assert batch.value.code == INVALID_REQUEST
    request = decode_message(
        b'{"jsonrpc":"2.0","id":7,"method":"initialize","params":{"protocolVersion":1}}'
    )
    assert request.id == 7 and request.method == "initialize"
    notification = decode_message(
        b'{"jsonrpc":"2.0","method":"session/cancel","params":{"sessionId":"s"}}'
    )
    assert not hasattr(notification, "id")
    response = decode_message(b'{"jsonrpc":"2.0","id":"abc","result":{"ok":true}}')
    assert response.result == {"ok": True}
    with pytest.raises(ACPRequestError) as remote:
        parse_rpc_response(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "error": {"code": -32002, "message": "missing", "data": {"x": 1}},
            }
        )
    assert remote.value.code == -32002
    assert remote.value.data == {"x": 1}
    with pytest.raises(ACPTransportError):
        parse_rpc_response({"jsonrpc": "2.0", "id": 1})

    text = "abc\né" * 50
    chunks = _split_text_chunks(text, 64)
    assert len(chunks) > 1
    assert "".join(chunks) == text
    assert all(len(msgspec.json.encode(chunk)) - 2 <= 64 for chunk in chunks)
    error = ACPError(INVALID_PARAMS, "bad", {"field": "x"})
    payload = rpc_error(1, error)
    assert payload["error"].code == INVALID_PARAMS
    assert payload["error"].data == {"field": "x"}


def test_types_wire_shapes_and_tagged_content():
    request = msgspec.convert(
        {
            "sessionId": "s1",
            "prompt": [
                {"type": "text", "text": "hello"},
                {"type": "resource_link", "uri": "file:///a", "name": "a"},
            ],
        },
        type=object,
    )
    assert request["sessionId"] == "s1"
    link = msgspec.convert(
        {"type": "resource_link", "uri": "file:///a", "name": "a"},
        type=ContentBlock,
    )
    assert isinstance(link, ResourceLinkContentBlock)
    text = msgspec.convert({"type": "text", "text": "hi"}, type=ContentBlock)
    assert isinstance(text, TextContentBlock)
    outcome = PermissionOutcome(
        outcome=PermissionOutcomeKind.CANCELLED,
    )
    assert msgspec.json.encode(outcome) == b'{"outcome":"cancelled"}'


@pytest.mark.asyncio
async def test_initialize_new_session_prompt_and_errors(tmp_path):
    async with _harness(agent_text="hello acp") as (_service, client, _srv, _conn):
        init = await client.initialize()
        assert init.protocol_version == 1
        assert init.auth_methods == []
        assert init.agent_info is not None
        assert init.agent_info.name == "msgflux-acp"

        session = await client.new_session(tmp_path)
        assert session.session_id.startswith("sess_")

        updates: list[dict] = []
        response = await client.prompt(
            session.session_id,
            "hello",
            on_update=lambda _session_id, update: updates.append(update),
        )
        assert response.stop_reason == "end_turn"
        chunks = [
            update
            for update in updates
            if update.get("sessionUpdate") == "agent_message_chunk"
        ]
        assert (
            "".join(
                update["content"]["text"]
                for update in chunks
                if update["content"]["type"] == "text"
            )
            == "hello acp"
        )
        assert chunks[0]["messageId"]

        with pytest.raises(ACPRequestError) as relative_cwd:
            await client.new_session("relative")
        assert relative_cwd.value.code == INVALID_PARAMS

        with pytest.raises(ACPRequestError) as mcp_error:
            await client.new_session(tmp_path, mcp_servers=[{"name": "m"}])
        assert mcp_error.value.code == INVALID_PARAMS

        with pytest.raises(ACPRequestError) as missing_session:
            await client.prompt("missing", "hello")
        assert missing_session.value.code == RESOURCE_NOT_FOUND
        assert missing_session.value.data == {"sessionId": "missing"}

        with pytest.raises(ACPRequestError) as image_error:
            await client.prompt(
                session.session_id,
                [
                    ImageContentBlock(
                        data="xx",
                        mime_type="image/png",
                    )
                ],
            )
        assert image_error.value.code == INVALID_PARAMS

        link_response = await client.prompt(
            session.session_id,
            [
                ResourceLinkContentBlock(
                    uri="file:///tmp/example.py",
                    name="example.py",
                    title="Example",
                )
            ],
        )
        assert link_response.stop_reason == "end_turn"


@pytest.mark.asyncio
async def test_pre_initialize_unknown_methods_and_unsupported_load(tmp_path):
    async with _harness() as (_service, client, _server, _conn):
        connection = client._require_connection()
        with pytest.raises(ACPRequestError) as pre_init:
            await connection.request(
                "session/new",
                {"cwd": str(tmp_path), "mcpServers": []},
            )
        assert pre_init.value.code == INVALID_REQUEST
        await client.initialize()
        with pytest.raises(ACPRequestError) as unknown:
            await connection.request("unknown/method", {})
        assert unknown.value.code == METHOD_NOT_FOUND
        with pytest.raises(ACPRequestError) as auth:
            await client.authenticate("missing")
        assert auth.value.code == INVALID_PARAMS
        with pytest.raises(ACPRequestError) as load:
            await client.load_session("sess-x", tmp_path)
        assert load.value.code == METHOD_NOT_FOUND


@pytest.mark.asyncio
async def test_tool_permission_allow_deny_and_always(tmp_path):
    calls: list[str] = []

    def lookup(query: str) -> str:
        calls.append(query)
        return f"found {query}"

    def agent_factory(_thread):
        return AgentSession(
            _agent(
                tools=[lookup],
                side_effect=[
                    _tool_response("lookup", {"query": "abc"}),
                    _response("final"),
                ],
            )
        )

    seen_permissions = []

    async def allow_once(params):
        seen_permissions.append(params)
        return "allow_once"

    async with _harness(
        agent_factory,
        server_kwargs={"request_permissions": True},
        client_kwargs={"permission_handler": allow_once},
    ) as (_service, client, _server, _conn):
        await client.initialize()
        session = await client.new_session(tmp_path)
        updates: list[dict] = []
        response = await client.prompt(
            session.session_id,
            "do lookup",
            on_update=lambda _sid, update: updates.append(update),
        )
        assert response.stop_reason == "end_turn"
        assert calls == ["abc"]
        assert len(seen_permissions) == 1
        permission = seen_permissions[0]
        assert permission.tool_call.tool_call_id == "call_1"
        assert {option.kind for option in permission.options} == {
            PermissionOptionKind.ALLOW_ONCE,
            PermissionOptionKind.ALLOW_ALWAYS,
            PermissionOptionKind.REJECT_ONCE,
            PermissionOptionKind.REJECT_ALWAYS,
        }
        tool_updates = [
            update
            for update in updates
            if update.get("sessionUpdate") in {"tool_call", "tool_call_update"}
        ]
        assert tool_updates[0]["sessionUpdate"] == "tool_call"
        assert tool_updates[0]["toolCallId"] == "call_1"
        assert tool_updates[0]["status"] == "pending"
        assert tool_updates[-1]["status"] == "completed"
        assert "found abc" in tool_updates[-1]["content"][0]["content"]["text"]

    calls.clear()

    async def reject_once(params):
        seen_permissions.append(params)
        return "reject_once"

    async with _harness(
        agent_factory,
        server_kwargs={"request_permissions": True},
        client_kwargs={"permission_handler": reject_once},
    ) as (_service, client, _server, _conn):
        await client.initialize()
        session = await client.new_session(tmp_path)
        updates = []
        response = await client.prompt(
            session.session_id,
            "do lookup",
            on_update=lambda _sid, update: updates.append(update),
        )
        assert response.stop_reason == "end_turn"
        assert calls == []
        blocked = [
            update
            for update in updates
            if update.get("sessionUpdate") == "tool_call_update"
            and update.get("status") == "failed"
        ]
        assert blocked
        assert "Permission denied" in blocked[0]["content"][0]["content"]["text"]

    calls.clear()
    second_calls: list[str] = []
    always_permissions = []

    def lookup2(query: str) -> str:
        second_calls.append(query)
        return "ok"

    async def allow_always(params):
        always_permissions.append(params)
        return "allow_always"

    def multi_factory(_thread):
        return AgentSession(
            _agent(
                tools=[lookup2],
                side_effect=[
                    _tool_response("lookup2", {"query": "same"}, call_id="call_a"),
                    _tool_response("lookup2", {"query": "same"}, call_id="call_b"),
                    _response("done"),
                ],
            )
        )

    async with _harness(
        multi_factory,
        server_kwargs={"request_permissions": True},
        client_kwargs={"permission_handler": allow_always},
    ) as (_service, client, _server, _conn):
        await client.initialize()
        session = await client.new_session(tmp_path)
        response = await client.prompt(session.session_id, "twice")
        assert response.stop_reason == "end_turn"
        assert second_calls == ["same", "same"]
        assert len(always_permissions) == 1


@pytest.mark.asyncio
async def test_default_client_permission_cancels_tool(tmp_path):
    calls: list[str] = []

    def lookup() -> str:
        calls.append("called")
        return "should not run"

    def factory(_thread):
        return AgentSession(
            _agent(
                tools=[lookup],
                side_effect=[_tool_response("lookup", {}), _response("after")],
            )
        )

    async with _harness(factory, server_kwargs={"request_permissions": True}) as (
        _service,
        client,
        _server,
        _conn,
    ):
        await client.initialize()
        session = await client.new_session(tmp_path)
        updates: list[dict] = []
        response = await client.prompt(
            session.session_id,
            "lookup",
            on_update=lambda _sid, update: updates.append(update),
        )
        assert response.stop_reason == "end_turn"
        assert calls == []
        assert any(
            update.get("sessionUpdate") == "tool_call_update"
            and update.get("status") == "failed"
            for update in updates
        )


@pytest.mark.asyncio
async def test_cancel_while_permission_pending(tmp_path):
    calls: list[str] = []
    permission_started = asyncio.Event()

    def lookup() -> str:
        calls.append("called")
        return "should not run"

    def factory(_thread):
        return AgentSession(
            _agent(
                tools=[lookup],
                side_effect=[_tool_response("lookup", {}), _response("after")],
            )
        )

    async def pending_permission(_params):
        permission_started.set()
        await asyncio.Event().wait()

    async with _harness(
        factory,
        server_kwargs={"request_permissions": True},
        client_kwargs={"permission_handler": pending_permission},
    ) as (_service, client, _server, _conn):
        await client.initialize()
        session = await client.new_session(tmp_path)
        task = asyncio.create_task(client.prompt(session.session_id, "lookup"))
        await asyncio.wait_for(permission_started.wait(), timeout=2)
        await client.cancel(session.session_id)
        response = await asyncio.wait_for(task, timeout=2)
        assert response.stop_reason == "cancelled"
        assert calls == []


@pytest.mark.asyncio
async def test_prompt_chunks_large_streamed_text(tmp_path):
    text = "line with newline\né " * 120

    def long_factory(_thread):
        return AgentSession(_agent(text))

    async with _harness(
        agent_factory=long_factory,
        server_kwargs={"max_text_chunk_bytes": 64},
    ) as (_service, client, _server, _conn):
        await client.initialize()
        session = await client.new_session(tmp_path)
        updates: list[dict] = []
        response = await client.prompt(
            session.session_id,
            "long",
            on_update=lambda _sid, update: updates.append(update),
        )
        assert response.stop_reason == "end_turn"
        chunks = [
            update
            for update in updates
            if update.get("sessionUpdate") == "agent_message_chunk"
        ]
        assert len(chunks) > 1
        assert "".join(chunk["content"]["text"] for chunk in chunks) == text
        assert all(
            len(msgspec.json.encode(chunk["content"]["text"])) - 2 <= 64
            for chunk in chunks
        )
        assert len({chunk["messageId"] for chunk in chunks}) == 1


@pytest.mark.asyncio
async def test_cancel_running_prompt(tmp_path):
    started = asyncio.Event()

    async def delayed(*_args, **_kwargs):
        started.set()
        signal = get_execution_context()["abort_signal"]
        await signal.wait()
        return _response("late")

    def delayed_factory(_thread):
        return AgentSession(_agent(side_effect=delayed))

    async with _harness(
        delayed_factory,
        server_kwargs={"request_permissions": False},
    ) as (_service, client, _server, _conn):
        await client.initialize()
        session = await client.new_session(tmp_path)
        task = asyncio.create_task(client.prompt(session.session_id, "slow"))
        await asyncio.wait_for(started.wait(), timeout=2)
        await client.cancel(session.session_id)
        response = await asyncio.wait_for(task, timeout=2)
        assert response.stop_reason == "cancelled"


@pytest.mark.asyncio
async def test_cancel_requested_maps_underlying_failure_to_cancelled(tmp_path):
    started = asyncio.Event()

    async def failing_after_abort(*_args, **_kwargs):
        started.set()
        signal = get_execution_context()["abort_signal"]
        await signal.wait()
        raise RuntimeError("model abort failure")

    def factory(_thread):
        return AgentSession(_agent(side_effect=failing_after_abort))

    async with _harness(
        factory,
        server_kwargs={"request_permissions": False},
    ) as (_service, client, _server, _conn):
        await client.initialize()
        session = await client.new_session(tmp_path)
        task = asyncio.create_task(client.prompt(session.session_id, "slow"))
        await asyncio.wait_for(started.wait(), timeout=2)
        await client.cancel(session.session_id)
        response = await asyncio.wait_for(task, timeout=2)
        assert response.stop_reason == "cancelled"


@pytest.mark.asyncio
async def test_acp_agent_tool_schema_and_call(tmp_path):
    async with _harness(agent_text="tool reply") as (_service, client, _server, _conn):
        await client.initialize()
        tool = ACPAgent(client=client, cwd=tmp_path)
        model = Mock()
        model.model_type = "chat_completion"
        coordinator = Agent(
            name="coordinator",
            model=model,
            tools=[tool],
            checkpoint_store=InMemoryCheckpointStore(),
        )
        schemas = coordinator.tool_library.get_tool_json_schemas()
        assert schemas[0]["function"]["name"] == "acp_agent"
        result = await tool.acall("hello")
        assert result == "tool reply"
        first_session = tool.session_id
        assert first_session is not None
        result_again = await tool.acall("again")
        assert result_again == "tool reply"
        assert tool.session_id == first_session
        with pytest.raises(RuntimeError, match="async"):
            tool("inside loop")


@pytest.mark.asyncio
async def test_agent_tool_overrides_and_restores_injected_permission_handler(tmp_path):
    calls: list[str] = []

    def lookup(query: str) -> str:
        calls.append(query)
        return "looked up"

    def factory(_thread):
        return AgentSession(
            _agent(
                tools=[lookup],
                side_effect=[
                    _tool_response("lookup", {"query": "q"}),
                    _response("final"),
                ],
            )
        )

    initial_permissions: list = []

    async def initial_handler(params):
        initial_permissions.append(params)
        return "reject_once"

    async def tool_handler(_params):
        return "allow_once"

    async with _harness(
        factory,
        server_kwargs={"request_permissions": True},
        client_kwargs={"permission_handler": initial_handler},
    ) as (_service, client, _server, _conn):
        await client.initialize()
        tool = ACPAgent(
            client=client,
            cwd=tmp_path,
            permission_handler=tool_handler,
        )
        result = await tool.acall("run")
        assert result == "final"
        assert calls == ["q"]
        assert initial_permissions == []
        assert client.permission_handler is initial_handler


@pytest.mark.asyncio
async def test_subagent_tools_require_permission_and_child_events_are_forwarded(
    tmp_path,
):
    calls: list[str] = []

    def lookup(query: str) -> str:
        calls.append(query)
        return f"found {query}"

    child_model = Mock()
    child_model.model_type = "chat_completion"
    child_model.acall = AsyncMock(
        side_effect=[
            _tool_response("lookup", {"query": "child"}, call_id="child_call"),
            _response("child done"),
        ]
    )
    child = Agent(
        name="child",
        model=child_model,
        tools=[lookup],
        checkpoint_store=InMemoryCheckpointStore(),
    )
    root_model = Mock()
    root_model.model_type = "chat_completion"
    root_model.acall = AsyncMock(
        side_effect=[
            _tool_response(
                "agent",
                {"name": "child", "message": "delegate"},
                call_id="call_agent",
            ),
            _response("root done"),
        ]
    )
    root = Agent(
        name="root",
        model=root_model,
        tools=[AgentTool(), child],
        config={"stream": True},
        checkpoint_store=InMemoryCheckpointStore(),
    )
    permission_tools: list[str | None] = []

    async def deny_child_tool(params):
        name = params.tool_call.name
        permission_tools.append(name)
        if name == "lookup":
            return "reject_once"
        return "allow_once"

    async with _harness(
        lambda _thread: AgentSession(root),
        server_kwargs={"request_permissions": True},
        client_kwargs={"permission_handler": deny_child_tool},
    ) as (_service, client, _server, _conn):
        await client.initialize()
        session = await client.new_session(tmp_path)
        updates: list[dict] = []
        response = await client.prompt(
            session.session_id,
            "delegate",
            on_update=lambda _sid, update: updates.append(update),
        )
        assert response.stop_reason == "end_turn"
        assert {"agent", "child", "lookup"}.issubset(set(permission_tools))
        assert calls == []
        assert any(
            update.get("sessionUpdate") == "agent_message_chunk"
            and update["content"].get("text") == "child done"
            for update in updates
        )
        assert any(
            update.get("sessionUpdate") == "agent_message_chunk"
            and update["content"].get("text") == "root done"
            for update in updates
        )
        assert any(
            update.get("sessionUpdate") == "tool_call_update"
            and update.get("status") == "failed"
            and "Permission denied" in update["content"][0]["content"]["text"]
            for update in updates
            if update.get("content")
        )


@pytest.mark.asyncio
async def test_concurrent_client_prompt_rejected_and_agent_serializes(tmp_path):
    started = asyncio.Event()
    release = asyncio.Event()

    async def delayed(*_args, **_kwargs):
        started.set()
        await release.wait()
        return _response("done")

    def factory(_thread):
        return AgentSession(_agent(side_effect=delayed))

    async with _harness(
        factory,
        server_kwargs={"request_permissions": False},
    ) as (_service, client, _server, _conn):
        await client.initialize()
        session = await client.new_session(tmp_path)
        first = asyncio.create_task(client.prompt(session.session_id, "first"))
        await asyncio.wait_for(started.wait(), timeout=2)
        with pytest.raises(ACPError) as concurrent:
            await client.prompt(session.session_id, "second")
        assert concurrent.value.code == INVALID_REQUEST
        release.set()
        assert (await first).stop_reason == "end_turn"

    def tool_factory(_thread):
        return AgentSession(_agent("tool reply"))

    async with _harness(tool_factory) as (_service, client, _server, _conn):
        await client.initialize()
        tool = ACPAgent(client=client, cwd=tmp_path)
        first_result, second_result = await asyncio.gather(
            tool.acall("one"),
            tool.acall("two"),
        )
        assert (first_result, second_result) == ("tool reply", "tool reply")


@pytest.mark.asyncio
async def test_aclose_interrupts_active_prompt_and_clears_sessions(tmp_path):
    started = asyncio.Event()

    async def delayed(*_args, **_kwargs):
        started.set()
        signal = get_execution_context()["abort_signal"]
        await signal.wait()
        return _response("late")

    async with _harness(
        lambda _thread: AgentSession(_agent(side_effect=delayed)),
        server_kwargs={"request_permissions": False},
    ) as (service, client, server, _conn):
        await client.initialize()
        session = await client.new_session(tmp_path)
        task = asyncio.create_task(client.prompt(session.session_id, "slow"))
        await asyncio.wait_for(started.wait(), timeout=2)
        await server.aclose()
        await asyncio.wait_for(task, timeout=5)
        assert server._sessions == {}
        assert (
            session.session_id not in {thread.thread_id for thread in service.threads()}
            or server._sessions == {}
        )


def test_codec_request_id_echo_and_malformed_response_handling():
    with pytest.raises(ACPError) as invalid:
        decode_message(b'{"jsonrpc":"2.0","id":7,"method":123}')
    assert invalid.value.code == INVALID_REQUEST
    assert invalid.value.request_id == 7
    with pytest.raises(ACPError) as bad_response:
        decode_message(
            b'{"jsonrpc":"2.0","id":"abc","error":{"code":"bad","message":"x"}}'
        )
    assert bad_response.value.is_response is True
    assert bad_response.value.request_id == "abc"


@pytest.mark.asyncio
async def test_transport_echoes_id_and_fails_malformed_response():
    client_to_server: asyncio.Queue[bytes] = asyncio.Queue()
    server_to_client: asyncio.Queue[bytes] = asyncio.Queue()
    server_connection = JsonRpcConnection(
        _QueueReader(client_to_server),
        _QueueWriter(server_to_client),
        on_request=lambda method, params: {},
    )
    await server_connection.start()
    try:
        client_to_server.put_nowait(b'{"jsonrpc":"2.0","id":7,"method":123}\n')
        raw = await asyncio.wait_for(server_to_client.get(), timeout=2)
        payload = msgspec.json.decode(raw)
        assert payload["id"] == 7
        assert payload["error"]["code"] == INVALID_REQUEST
    finally:
        await server_connection.aclose()

    client_to_server = asyncio.Queue()
    server_to_client = asyncio.Queue()
    client_connection = JsonRpcConnection(
        _QueueReader(server_to_client),
        _QueueWriter(client_to_server),
    )
    await client_connection.start()
    try:
        request_task = asyncio.create_task(client_connection.request("ping", {}))
        request_raw = await asyncio.wait_for(client_to_server.get(), timeout=2)
        request_id = msgspec.json.decode(request_raw)["id"]
        server_to_client.put_nowait(
            msgspec.json.encode(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {"code": "bad", "message": "broken"},
                }
            )
            + b"\n"
        )
        with pytest.raises(ACPTransportError, match="Invalid ACP response"):
            await asyncio.wait_for(request_task, timeout=2)
        await asyncio.sleep(0)
        assert client_to_server.empty()
    finally:
        await client_connection.aclose()


@pytest.mark.asyncio
async def test_threaded_reader_enforces_line_size_and_reports_eof():
    import io

    reader = ThreadedLineReader(io.BytesIO(b"a" * 20 + b"\n"), max_line_bytes=16)
    with pytest.raises(ValueError, match="exceeds"):
        await reader.readline()
    normal = ThreadedLineReader(io.BytesIO(b"hello\nworld\n"), max_line_bytes=16)
    assert await normal.readline() == b"hello\n"
    assert await normal.readline() == b"world\n"
    assert await normal.readline() == b""


@pytest.mark.asyncio
async def test_cancelled_update_callback_does_not_wedge_session(tmp_path):
    def factory(_thread):
        return AgentSession(
            _agent(side_effect=[_response("first"), _response("second")])
        )

    cancelled_callbacks = []

    async def cancelling_update(_session_id, update):
        if update.get("sessionUpdate") == "agent_message_chunk":
            cancelled_callbacks.append(update)
            raise asyncio.CancelledError

    async with _harness(factory) as (_service, client, _server, _conn):
        await client.initialize()
        session = await client.new_session(tmp_path)
        first = await asyncio.wait_for(
            client.prompt(
                session.session_id,
                "one",
                on_update=cancelling_update,
            ),
            timeout=2,
        )
        assert first.stop_reason == "end_turn"
        assert cancelled_callbacks
        received: list[str] = []

        async def collect(_session_id, update):
            if update.get("sessionUpdate") == "agent_message_chunk":
                content = update.get("content") or {}
                if content.get("type") == "text":
                    received.append(content["text"])

        second = await asyncio.wait_for(
            client.prompt(
                session.session_id,
                "two",
                on_update=collect,
            ),
            timeout=2,
        )
        assert second.stop_reason == "end_turn"
        assert "".join(received) == "second"


@pytest.mark.asyncio
async def test_dispatcher_failure_before_barrier_is_reported_and_recovers(tmp_path):
    def factory(_thread):
        return AgentSession(
            _agent(side_effect=[_response("first"), _response("second")])
        )

    async def kill_dispatcher(_session_id, update):
        if update.get("sessionUpdate") == "agent_message_chunk":
            task = asyncio.current_task()
            if task is not None:
                task.cancel()
            await asyncio.sleep(0)

    async with _harness(factory) as (_service, client, _server, _conn):
        await client.initialize()
        session = await client.new_session(tmp_path)
        with pytest.raises(ACPTransportError):
            await asyncio.wait_for(
                client.prompt(
                    session.session_id,
                    "one",
                    on_update=kill_dispatcher,
                ),
                timeout=2,
            )
        second = await asyncio.wait_for(
            client.prompt(session.session_id, "two"),
            timeout=2,
        )
        assert second.stop_reason == "end_turn"


@pytest.mark.asyncio
async def test_update_dispatcher_failure_rejects_barriers_and_recovers(tmp_path):
    def factory(_thread):
        return AgentSession(
            _agent(side_effect=[_response("first"), _response("second")])
        )

    started = asyncio.Event()
    release = asyncio.Event()

    async def blocking_update(_session_id, _update):
        started.set()
        await release.wait()

    async with _harness(factory) as (_service, client, _server, _conn):
        await client.initialize()
        session = await client.new_session(tmp_path)
        prompt_task = asyncio.create_task(
            client.prompt(session.session_id, "one", on_update=blocking_update)
        )
        await asyncio.wait_for(started.wait(), timeout=2)
        dispatcher = client._update_dispatchers[session.session_id]

        async def wait_barrier():
            while not dispatcher._barriers:
                await asyncio.sleep(0)

        await asyncio.wait_for(wait_barrier(), timeout=2)
        dispatcher._task.cancel()
        with pytest.raises(ACPTransportError):
            await asyncio.wait_for(prompt_task, timeout=2)
        release.set()
        second = await asyncio.wait_for(
            client.prompt(session.session_id, "two"),
            timeout=2,
        )
        assert second.stop_reason == "end_turn"


@pytest.mark.asyncio
async def test_update_callback_can_issue_acp_calls_during_turn(tmp_path):
    def factory(_thread):
        return AgentSession(_agent("callback reply"))

    async with _harness(factory) as (_service, client, _server, _conn):
        await client.initialize()
        session = await client.new_session(tmp_path)
        nested_sessions = []

        async def on_update(_session_id, update):
            if (
                update.get("sessionUpdate") == "agent_message_chunk"
                and not nested_sessions
            ):
                nested = await asyncio.wait_for(
                    client.new_session(tmp_path),
                    timeout=2,
                )
                nested_sessions.append(nested.session_id)

        response = await asyncio.wait_for(
            client.prompt(session.session_id, "hello", on_update=on_update),
            timeout=3,
        )
        assert response.stop_reason == "end_turn"
        assert nested_sessions


@pytest.mark.asyncio
async def test_transport_eof_does_not_discard_resolved_response():
    reader_queue: asyncio.Queue[bytes] = asyncio.Queue()
    writer_queue: asyncio.Queue[bytes] = asyncio.Queue()
    started = asyncio.Event()
    release = asyncio.Event()

    async def pending_notification(_method, _params):
        started.set()
        await release.wait()

    connection = JsonRpcConnection(
        _QueueReader(reader_queue),
        _QueueWriter(writer_queue),
        on_notification=pending_notification,
    )
    await connection.start()
    try:
        request_task = asyncio.create_task(connection.request("ping", {}))
        request_raw = await asyncio.wait_for(writer_queue.get(), timeout=2)
        request_id = msgspec.json.decode(request_raw)["id"]
        notification = msgspec.json.encode(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": "s",
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": "hi"},
                    },
                },
            }
        )
        response = msgspec.json.encode(
            {"jsonrpc": "2.0", "id": request_id, "result": {"ok": True}}
        )
        reader_queue.put_nowait(notification + b"\n")
        reader_queue.put_nowait(response + b"\n")
        reader_queue.put_nowait(b"")
        result = await asyncio.wait_for(request_task, timeout=2)
        assert result == {"ok": True}
        await asyncio.wait_for(started.wait(), timeout=2)
        assert not release.is_set()
        release.set()
    finally:
        release.set()
        await connection.aclose()


@pytest.mark.asyncio
async def test_prompt_waits_for_slow_async_update_callbacks(tmp_path):
    text = "stream chunk with unicode é and newline\n" * 40

    def factory(_thread):
        return AgentSession(_agent(text))

    received: list[str] = []

    async def slow_update(_session_id, update):
        await asyncio.sleep(0.002)
        if update.get("sessionUpdate") == "agent_message_chunk":
            content = update.get("content") or {}
            if content.get("type") == "text":
                received.append(content["text"])

    async with _harness(
        factory,
        server_kwargs={"max_text_chunk_bytes": 64},
        client_kwargs={"update_handler": slow_update},
    ) as (_service, client, _server, _conn):
        await client.initialize()
        session = await client.new_session(tmp_path)
        response = await client.prompt(session.session_id, "stream")
        assert response.stop_reason == "end_turn"
        assert len(received) > 1
        assert "".join(received) == text


@pytest.mark.asyncio
async def test_shared_client_scopes_permission_handlers_per_session(tmp_path):
    calls: list[str] = []

    def lookup(query: str) -> str:
        calls.append(query)
        return "looked up"

    def factory(_thread):
        return AgentSession(
            _agent(
                tools=[lookup],
                side_effect=[
                    _tool_response("lookup", {"query": "same"}),
                    _response("final"),
                ],
            )
        )

    async with _harness(
        factory,
        server_kwargs={"request_permissions": True},
    ) as (_service, client, _server, _conn):
        await client.initialize()
        seen: list[tuple[str, str | None]] = []

        async def allow_handler(params):
            seen.append(("allow", params.tool_call.tool_call_id))
            return "allow_once"

        async def reject_handler(params):
            seen.append(("reject", params.tool_call.tool_call_id))
            return "reject_once"

        allow_tool = ACPAgent(
            client=client,
            cwd=tmp_path,
            permission_handler=allow_handler,
        )
        reject_tool = ACPAgent(
            client=client,
            cwd=tmp_path,
            permission_handler=reject_handler,
        )
        results = await asyncio.gather(
            allow_tool.acall("go allow"),
            reject_tool.acall("go reject"),
        )
        assert results == ["final", "final"]
        assert calls == ["same"]
        assert len(seen) == 2
        assert {policy for policy, _ in seen} == {"allow", "reject"}
        assert allow_tool.session_id != reject_tool.session_id
        assert client.permission_handler is None


@pytest.mark.asyncio
async def test_session_new_connects_stdio_mcp_servers(tmp_path):
    script = Path(__file__).with_name("mcp_stdio_fixture.py")

    def factory(_thread):
        return AgentSession(
            _agent(
                tools=[],
                side_effect=[
                    _tool_response("demo__echo", {"text": "hello mcp"}),
                    _response("mcp done"),
                ],
            )
        )

    async with _harness(
        factory,
        server_kwargs={"request_permissions": True},
    ) as (_service, client, server, _conn):
        await client.initialize()
        session = await client.new_session(
            tmp_path,
            mcp_servers=[
                {
                    "name": "demo",
                    "command": sys.executable,
                    "args": [str(script)],
                    "env": [{"name": "ACP_MCP_MARK", "value": "1"}],
                }
            ],
        )
        agent = server._sessions[session.session_id].lease.session.agent
        assert "demo__echo" in agent.tool_library.get_tool_names()
        permission_tools: list[str | None] = []

        async def allow_mcp_tool(params):
            permission_tools.append(params.tool_call.name)
            return "allow_once"

        # Reconnect through a fresh prompt with a scoped handler.
        updates: list[dict] = []
        response = await client.prompt(
            session.session_id,
            "call mcp",
            on_update=lambda _sid, update: updates.append(update),
            permission_handler=allow_mcp_tool,
        )
        assert response.stop_reason == "end_turn"
        assert "demo__echo" in permission_tools
        assert any(
            update.get("sessionUpdate") == "tool_call_update"
            and update.get("status") == "completed"
            and "echo:hello mcp" in update["content"][0]["content"]["text"]
            for update in updates
            if update.get("content")
        )

        with pytest.raises(ACPRequestError) as http_error:
            await client.new_session(
                tmp_path,
                mcp_servers=[
                    {
                        "type": "http",
                        "name": "remote",
                        "url": "http://127.0.0.1:1/mcp",
                    }
                ],
            )
        assert http_error.value.code == INVALID_PARAMS


@pytest.mark.asyncio
async def test_cli_config_manifest_subprocess(tmp_path):
    script = Path(sys.executable).with_name("msgflux-acp")
    if not script.exists():
        pytest.skip("msgflux-acp console script is not installed")
    config_path = tmp_path / "service.toml"
    config_path.write_text(
        "[defaults]\nagent = 'main'\n\n"
        "[agents.main]\n"
        "factory = 'tests.protocols.acp.test_acp:cli_session'\n"
    )
    runtime_dir = tmp_path / "runtime"
    client = await ACPClient.connect(
        str(script),
        args=[
            "--config",
            str(config_path),
            "--runtime-dir",
            str(runtime_dir),
            "--cwd",
            str(_REPO_ROOT),
        ],
        cwd=_REPO_ROOT,
        permission_handler=lambda params: None,
    )
    try:
        init = client.initialize_response
        assert init is not None
        assert init.protocol_version == 1
        session = await client.new_session(tmp_path)
        updates: list[dict] = []
        response = await client.prompt(
            session.session_id,
            "hello config",
            on_update=lambda _sid, update: updates.append(update),
        )
        assert response.stop_reason == "end_turn"
        text = "".join(
            update["content"]["text"]
            for update in updates
            if update.get("sessionUpdate") == "agent_message_chunk"
            and update["content"].get("type") == "text"
        )
        assert text == "hello from cli"
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_cli_stdio_subprocess(tmp_path):
    script = Path(sys.executable).with_name("msgflux-acp")
    if not script.exists():
        pytest.skip("msgflux-acp console script is not installed")
    runtime_dir = tmp_path / "runtime"
    client = await ACPClient.connect(
        str(script),
        args=[
            "--factory",
            "tests.protocols.acp.test_acp:cli_session",
            "--runtime-dir",
            str(runtime_dir),
            "--cwd",
            str(_REPO_ROOT),
        ],
        cwd=_REPO_ROOT,
        permission_handler=lambda params: None,
    )
    try:
        assert client.initialize_response is not None
        assert client.initialize_response.protocol_version == 1
        session = await client.new_session(tmp_path)
        updates: list[dict] = []
        response = await client.prompt(
            session.session_id,
            "hello cli",
            on_update=lambda _sid, update: updates.append(update),
        )
        assert response.stop_reason == "end_turn"
        text = "".join(
            update["content"]["text"]
            for update in updates
            if update.get("sessionUpdate") == "agent_message_chunk"
            and update["content"].get("type") == "text"
        )
        assert text == "hello from cli"
        assert (runtime_dir / "service.sqlite3").exists()
    finally:
        await client.close()
