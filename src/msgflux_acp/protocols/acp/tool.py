"""Plain callable msgflux tool for delegating to an ACP agent."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from msgflux_acp.protocols.acp.client import ACPClient, PermissionHandler
from msgflux_acp.protocols.acp.types import (
    PermissionOptionKind,
    RequestPermissionParams,
)


def _first_allow_option(params: RequestPermissionParams) -> str | None:
    for option in params.options:
        if option.kind in {
            PermissionOptionKind.ALLOW_ONCE,
            PermissionOptionKind.ALLOW_ALWAYS,
        }:
            return option.option_id
    return None


class ACPAgent:
    """Query an ACP agent and return its streamed text response.

    Use an instance in a msgflux Agent's ``tools`` list.
    """

    name = "acp_agent"
    display_name = "ACP Agent"
    annotations = {"message": str, "return": str}

    def __init__(
        self,
        command: str | Sequence[str] | None = None,
        *,
        args: Sequence[str] | None = None,
        cwd: str | Path | None = None,
        env: dict[str, str] | None = None,
        name: str | None = None,
        client: ACPClient | None = None,
        permission_handler: PermissionHandler | None = None,
        auto_approve: bool = False,
        stderr_handler: Any = None,
        max_line_bytes: int = 4 * 1024 * 1024,
    ) -> None:
        if name is not None:
            if not isinstance(name, str) or not name.strip():
                raise ValueError("`name` must be a non-empty string")
            self.name = name
        if command is None and client is None:
            raise ValueError("provide `command` or `client`")
        if command is not None and client is not None:
            raise ValueError("provide either `command` or `client`, not both")
        if not isinstance(auto_approve, bool):
            raise TypeError("`auto_approve` must be a boolean")
        self.command = command
        self.args = tuple(args or ())
        cwd_path = Path(cwd).expanduser() if cwd is not None else Path.cwd()
        if not cwd_path.is_absolute():
            raise ValueError("`cwd` must be an absolute path")
        self.cwd = cwd_path
        self.env = env
        self.client = client
        self.permission_handler = permission_handler
        self.auto_approve = auto_approve
        self.stderr_handler = stderr_handler
        self.max_line_bytes = max_line_bytes
        self.session_id: str | None = None
        self.last_stop_reason: str | None = None
        self._lock = asyncio.Lock()

    def _selected_permission_handler(self) -> PermissionHandler | None:
        if self.permission_handler is not None:
            return self.permission_handler
        if self.auto_approve:
            return _first_allow_option
        return None

    async def _run(self, message: str) -> str:
        async with self._lock:
            return await self._run_unlocked(message)

    async def _run_unlocked(self, message: str) -> str:  # noqa: C901
        if not isinstance(message, str) or not message.strip():
            raise ValueError("`message` must be a non-empty string")
        owned = self.client is None
        client = self.client
        handler = self._selected_permission_handler()
        if owned:
            client = ACPClient(
                self.command,
                args=self.args,
                cwd=self.cwd,
                env=self.env,
                permission_handler=handler,
                stderr_handler=self.stderr_handler,
                max_line_bytes=self.max_line_bytes,
            )
        if client is None:
            raise RuntimeError("ACP client is unavailable")
        previous_handler = client.permission_handler
        overridden = False
        if handler is not None and previous_handler is not handler:
            client.permission_handler = handler
            overridden = True
        try:
            await client.start()
            await client.initialize()
            session_id = self.session_id
            if session_id is None:
                response = await client.new_session(self.cwd)
                session_id = response.session_id
                self.session_id = session_id
            chunks: list[str] = []

            def on_update(_session_id: str, update: dict[str, Any]) -> None:
                if update.get("sessionUpdate") != "agent_message_chunk":
                    return
                content = update.get("content")
                if (
                    isinstance(content, dict)
                    and content.get("type") == "text"
                    and isinstance(content.get("text"), str)
                ):
                    chunks.append(content["text"])

            response = await client.prompt(session_id, message, on_update=on_update)
            self.last_stop_reason = response.stop_reason
            return "".join(chunks)
        finally:
            if overridden and client.permission_handler is handler:
                client.permission_handler = previous_handler
            if owned:
                await client.close()
                self.session_id = None

    async def acall(self, message: str) -> str:
        return await self._run(message)

    def __call__(self, message: str) -> str:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self._run(message))
        raise RuntimeError("ACPAgent is async; use `await acall(...)` here")


__all__ = ["ACPAgent"]
