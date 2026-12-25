"""Live ACP tests using a real msgflux model provider."""

from __future__ import annotations

import asyncio
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from msgflux.data.stores import InMemoryCheckpointStore
from msgflux.nn import Agent
from msgflux.runtime.service import AgentService, AgentSession, SQLiteServiceStore

from msgflux_acp import ACPAgentServer, ACPClient
from msgflux_acp.protocols.acp.transport import JsonRpcConnection

pytestmark = pytest.mark.skipif(
    not os.environ.get("OPENCODE_GO_API_KEY"),
    reason="OPENCODE_GO_API_KEY is required for live ACP tests",
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_MODEL_ID = "opencode-go/deepseek-v4.1-flash"


def _live_agent(models: list):
    import msgflux as mf

    model = mf.Model.chat_completion(_MODEL_ID)
    models.append(model)
    return Agent(
        name="main",
        model=model,
        system_prompt="You are a concise assistant. Follow exact output instructions.",
        config={"stream": True},
        checkpoint_store=InMemoryCheckpointStore(),
    )


def live_cli_session(_thread):
    models: list = []
    return AgentSession(_live_agent(models))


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


@asynccontextmanager
async def _live_harness():
    models: list = []
    service = AgentService(store=SQLiteServiceStore(), default_agent="main")
    service.register(
        "main",
        lambda _thread: AgentSession(_live_agent(models)),
    )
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
    server = ACPAgentServer(service, request_permissions=False)
    server.attach(server_connection)
    await server_connection.start()
    client = ACPClient(connection=client_connection)
    await client.start()
    try:
        yield client
    finally:
        await client.close()
        await server.aclose()
        await server_connection.aclose()
        await service.aclose()
        service.store.close()
        for model in models:
            await model.aclose()


@pytest.mark.asyncio
async def test_live_acp_prompt_streams_text(tmp_path):
    async with _live_harness() as client:
        init = await client.initialize()
        assert init.protocol_version == 1
        session = await client.new_session(tmp_path)
        updates: list[dict] = []
        response = await client.prompt(
            session.session_id,
            "Reply with exactly LIVE_ACP_OK and nothing else.",
            on_update=lambda _sid, update: updates.append(update),
        )
        assert response.stop_reason == "end_turn"
        chunks = [
            update["content"]["text"]
            for update in updates
            if update.get("sessionUpdate") == "agent_message_chunk"
            and update["content"].get("type") == "text"
        ]
        assert chunks
        text = "".join(chunks).upper()
        assert "LIVE" in text and "OK" in text


@pytest.mark.asyncio
async def test_live_acp_cli_subprocess(tmp_path):
    script = Path(sys.executable).with_name("msgflux-acp")
    if not script.exists():
        pytest.skip("msgflux-acp console script is not installed")
    runtime_dir = tmp_path / "runtime"
    client = await ACPClient.connect(
        str(script),
        args=[
            "--factory",
            "tests.protocols.acp.test_live_acp:live_cli_session",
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
        session = await client.new_session(tmp_path)
        updates: list[dict] = []
        response = await client.prompt(
            session.session_id,
            "Reply with exactly LIVE_ACP_CLI_OK and nothing else.",
            on_update=lambda _sid, update: updates.append(update),
        )
        assert response.stop_reason == "end_turn"
        text = "".join(
            update["content"]["text"]
            for update in updates
            if update.get("sessionUpdate") == "agent_message_chunk"
            and update["content"].get("type") == "text"
        )
        upper = text.upper()
        assert "LIVE" in upper and "OK" in upper
    finally:
        await client.close()
