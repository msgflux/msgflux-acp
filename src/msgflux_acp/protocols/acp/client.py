"""Asynchronous ACP v1 client over stdio or an existing JSON-RPC connection."""

from __future__ import annotations

import asyncio
import inspect
import logging
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import msgspec

from msgflux_acp import __version__
from msgflux_acp.protocols.acp.errors import (
    INTERNAL_ERROR,
    INVALID_PARAMS,
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    ACPError,
    ACPTransportError,
)
from msgflux_acp.protocols.acp.transport import JsonRpcConnection
from msgflux_acp.protocols.acp.types import (
    ACP_PROTOCOL_VERSION,
    ClientCapabilities,
    ContentBlock,
    Implementation,
    InitializeRequest,
    InitializeResponse,
    PermissionOutcome,
    PermissionOutcomeKind,
    PromptResponse,
    RequestPermissionParams,
    RequestPermissionResponse,
    SessionCancelParams,
    SessionNewRequest,
    SessionNewResponse,
    SessionPromptRequest,
    TextContentBlock,
)

logger = logging.getLogger("msgflux_acp")

PermissionHandler = Callable[[RequestPermissionParams], Any]
UpdateHandler = Callable[[str, dict[str, Any]], Any]
StderrHandler = Callable[[str], Any]


class _SessionUpdateDispatcher:
    """Serialized per-session delivery of session/update notifications."""

    def __init__(self, client: ACPClient, session_id: str) -> None:
        self._client = client
        self._session_id = session_id
        self._queue: asyncio.Queue[tuple[str, Any] | None] = asyncio.Queue()
        self._barriers: set[asyncio.Future[None]] = set()
        self._failure: BaseException | None = None
        self._task = asyncio.create_task(self._run())

    @property
    def done(self) -> bool:
        return self._task.done()

    @property
    def failure(self) -> BaseException:
        return self._failure or ACPTransportError(
            "ACP session update dispatcher stopped"
        )

    def enqueue(self, update: dict[str, Any]) -> None:
        self._queue.put_nowait(("update", update))

    def _barrier_done(self, future: asyncio.Future[None]) -> None:
        self._barriers.discard(future)
        if not future.cancelled():
            future.exception()

    def barrier(self) -> asyncio.Future[None]:
        loop = asyncio.get_running_loop()
        future: asyncio.Future[None] = loop.create_future()
        if self._task.done():
            future.set_exception(self.failure)
            return future
        self._barriers.add(future)
        future.add_done_callback(self._barrier_done)
        self._queue.put_nowait(("barrier", future))
        return future

    def _fail_barriers(self, error: BaseException) -> None:
        for future in tuple(self._barriers):
            if not future.done():
                future.set_exception(error)
        self._barriers.clear()

    async def _run(self) -> None:
        failure: BaseException | None = None
        try:
            while True:
                item = await self._queue.get()
                if item is None:
                    return
                kind, value = item
                if kind == "barrier":
                    if not value.done():
                        value.set_result(None)
                    continue
                await self._client._deliver_update(self._session_id, value)
        except asyncio.CancelledError:
            failure = ACPTransportError("ACP session update dispatcher stopped")
            raise
        except Exception as error:
            failure = ACPTransportError(
                f"ACP session update dispatcher failed: {error}"
            )
            logger.exception("ACP session update dispatcher failed")
        finally:
            if failure is None:
                failure = ACPTransportError("ACP session update dispatcher stopped")
            self._failure = failure
            self._fail_barriers(failure)
            self._client._dispatcher_stopped(
                self._session_id,
                self,
                failure,
            )

    async def aclose(self, error: BaseException) -> None:
        self._fail_barriers(error)
        if not self._task.done():
            self._task.cancel()
        await asyncio.gather(self._task, return_exceptions=True)


class ACPClient:
    """Async ACP v1 client for one agent subprocess or connection."""

    def __init__(
        self,
        command: str | Sequence[str] | None = None,
        *,
        args: Sequence[str] | None = None,
        cwd: str | Path | None = None,
        env: Mapping[str, str] | None = None,
        client_info: Implementation | None = None,
        client_capabilities: ClientCapabilities | None = None,
        permission_handler: PermissionHandler | None = None,
        update_handler: UpdateHandler | None = None,
        stderr_handler: StderrHandler | None = None,
        max_line_bytes: int = 4 * 1024 * 1024,
        connection: JsonRpcConnection | None = None,
    ) -> None:
        if connection is None and command is None:
            raise ValueError("provide `command` or `connection`")
        if connection is not None and command is not None:
            raise ValueError("provide either `command` or `connection`, not both")
        if isinstance(command, str):
            argv = [command]
        elif command is not None:
            argv = list(command)
        else:
            argv = []
        if args:
            argv.extend(str(item) for item in args)
        if command is not None and (not argv or not argv[0]):
            raise ValueError("`command` must be non-empty")
        if (
            isinstance(max_line_bytes, bool)
            or not isinstance(max_line_bytes, int)
            or max_line_bytes <= 0
        ):
            raise ValueError("`max_line_bytes` must be a positive integer")
        self.command = argv
        self.cwd = cwd
        self.env = dict(env) if env is not None else None
        self.client_info = client_info or Implementation(
            name="msgflux-acp",
            title="msgflux ACP client",
            version=__version__,
        )
        self.client_capabilities = client_capabilities or ClientCapabilities()
        self.permission_handler = permission_handler
        self.update_handler = update_handler
        self.stderr_handler = stderr_handler
        self.max_line_bytes = max_line_bytes
        self._external_connection = connection
        self._connection: JsonRpcConnection | None = None
        self._process: asyncio.subprocess.Process | None = None
        self._stderr_task: asyncio.Task[Any] | None = None
        self._initialized = False
        self._init_response: InitializeResponse | None = None
        self._update_handlers: dict[str, list[UpdateHandler]] = {}
        self._prompt_cancel_events: dict[str, asyncio.Event] = {}
        self._turn_permission_handlers: dict[str, PermissionHandler] = {}
        self._update_dispatchers: dict[str, _SessionUpdateDispatcher] = {}
        self._update_failures: dict[str, BaseException] = {}

    @classmethod
    async def connect(
        cls,
        command: str | Sequence[str],
        *,
        args: Sequence[str] | None = None,
        cwd: str | Path | None = None,
        env: Mapping[str, str] | None = None,
        client_info: Implementation | None = None,
        client_capabilities: ClientCapabilities | None = None,
        permission_handler: PermissionHandler | None = None,
        update_handler: UpdateHandler | None = None,
        stderr_handler: StderrHandler | None = None,
        max_line_bytes: int = 4 * 1024 * 1024,
    ) -> ACPClient:
        """Spawn an ACP agent subprocess and complete initialize."""
        client = cls(
            command,
            args=args,
            cwd=cwd,
            env=env,
            client_info=client_info,
            client_capabilities=client_capabilities,
            permission_handler=permission_handler,
            update_handler=update_handler,
            stderr_handler=stderr_handler,
            max_line_bytes=max_line_bytes,
        )
        try:
            await client.start()
            await client.initialize()
        except BaseException:
            await client.close()
            raise
        return client

    @property
    def initialized(self) -> bool:
        return self._initialized

    @property
    def initialize_response(self) -> InitializeResponse | None:
        return self._init_response

    @property
    def agent_info(self) -> Implementation | None:
        return None if self._init_response is None else self._init_response.agent_info

    async def start(self) -> None:
        """Start the subprocess or attach to an injected connection."""
        if self._connection is not None:
            return
        if self._external_connection is not None:
            self._connection = self._external_connection
            self._connection.set_handlers(
                on_request=self._handle_request,
                on_notification=self._handle_notification,
            )
            await self._connection.start()
            return
        child_env = None
        if self.env is not None:
            child_env = {**os.environ, **self.env}
        try:
            process = await asyncio.create_subprocess_exec(
                *self.command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=self.cwd,
                env=child_env,
                limit=self.max_line_bytes,
            )
        except (OSError, ValueError) as error:
            raise ACPTransportError(f"Failed to launch ACP agent: {error}") from error
        if process.stdin is None or process.stdout is None or process.stderr is None:
            process.kill()
            await process.wait()
            raise ACPTransportError("ACP subprocess did not expose piped stdio")
        self._process = process
        self._connection = JsonRpcConnection(
            process.stdout,
            process.stdin,
            on_request=self._handle_request,
            on_notification=self._handle_notification,
        )
        self._stderr_task = asyncio.create_task(self._drain_stderr(process))
        await self._connection.start()

    async def _emit_stderr_line(self, raw: bytes) -> None:
        line = raw.decode("utf-8", "replace").rstrip("\r\n")
        if self.stderr_handler is None:
            logger.debug("ACP agent stderr: %s", line)
            return
        try:
            result = self.stderr_handler(line)
            if inspect.isawaitable(result):
                await result
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.debug("ACP stderr handler failed", exc_info=True)

    async def _drain_stderr(self, process: asyncio.subprocess.Process) -> None:
        stream = process.stderr
        if stream is None:
            return
        buffer = b""
        try:
            while True:
                chunk = await stream.read(64 * 1024)
                if not chunk:
                    break
                buffer += chunk
                while b"\n" in buffer:
                    line, buffer = buffer.split(b"\n", 1)
                    await self._emit_stderr_line(line)
                if len(buffer) >= self.max_line_bytes:
                    line, buffer = buffer, b""
                    await self._emit_stderr_line(line)
            if buffer:
                await self._emit_stderr_line(buffer)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.debug("ACP stderr drain failed", exc_info=True)

    async def initialize(self) -> InitializeResponse:
        """Perform ACP protocol negotiation if not already done."""
        if self._initialized and self._init_response is not None:
            return self._init_response
        await self.start()
        connection = self._require_connection()
        request = InitializeRequest(
            protocol_version=ACP_PROTOCOL_VERSION,
            client_capabilities=self.client_capabilities,
            client_info=self.client_info,
        )
        raw = await connection.request("initialize", msgspec.to_builtins(request))
        try:
            response = msgspec.convert(
                raw,
                type=InitializeResponse,
                strict=False,
            )
        except (msgspec.ValidationError, TypeError, ValueError) as error:
            raise ACPTransportError(
                "Invalid initialize response from ACP agent"
            ) from error
        if response.protocol_version != ACP_PROTOCOL_VERSION:
            raise ACPTransportError(
                f"Unsupported ACP protocol version {response.protocol_version}; "
                f"expected {ACP_PROTOCOL_VERSION}"
            )
        self._init_response = response
        self._initialized = True
        return response

    async def new_session(
        self,
        cwd: str | Path,
        *,
        mcp_servers: Sequence[Mapping[str, Any]] | None = None,
    ) -> SessionNewResponse:
        """Create one ACP session in an absolute working directory."""
        await self.initialize()
        request = SessionNewRequest(
            cwd=str(cwd),
            mcp_servers=[dict(server) for server in (mcp_servers or ())],
        )
        raw = await self._require_connection().request(
            "session/new",
            msgspec.to_builtins(request),
        )
        try:
            return msgspec.convert(raw, type=SessionNewResponse, strict=False)
        except (msgspec.ValidationError, TypeError, ValueError) as error:
            raise ACPTransportError(
                "Invalid session/new response from ACP agent"
            ) from error

    async def load_session(
        self,
        session_id: str,
        cwd: str | Path,
        *,
        mcp_servers: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        """Request replay/loading of an existing ACP session."""
        await self.initialize()
        params = {
            "sessionId": session_id,
            "cwd": str(cwd),
            "mcpServers": [dict(server) for server in (mcp_servers or ())],
        }
        await self._require_connection().request("session/load", params)

    async def authenticate(self, method_id: str) -> None:
        """Authenticate with an advertised ACP auth method."""
        await self.initialize()
        await self._require_connection().request(
            "authenticate",
            {"methodId": method_id},
        )

    async def prompt(  # noqa: C901
        self,
        session_id: str,
        prompt: str | Sequence[ContentBlock],
        *,
        on_update: UpdateHandler | None = None,
        permission_handler: PermissionHandler | None = None,
    ) -> PromptResponse:
        """Run one prompt turn and return its ACP stop reason.

        Cancelling the local task does not cancel the remote turn; call
        :meth:`cancel` first and then await the prompt response.
        """
        if session_id in self._prompt_cancel_events:
            raise ACPError(
                INVALID_REQUEST,
                f"Session {session_id!r} already has an active prompt",
            )
        cancel_event = asyncio.Event()
        self._prompt_cancel_events[session_id] = cancel_event
        self._update_failures.pop(session_id, None)
        if permission_handler is not None:
            self._turn_permission_handlers[session_id] = permission_handler
        handlers: list[UpdateHandler] | None = None
        try:
            await self.initialize()
            if isinstance(prompt, str):
                blocks: list[ContentBlock] = [TextContentBlock(text=prompt)]
            else:
                blocks = list(prompt)
            if not blocks:
                raise ValueError("`prompt` must contain at least one content block")
            request = SessionPromptRequest(session_id=session_id, prompt=blocks)
            handlers = self._update_handlers.setdefault(session_id, [])
            if on_update is not None:
                handlers.append(on_update)
            try:
                raw = await self._require_connection().request(
                    "session/prompt",
                    msgspec.to_builtins(request),
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                try:
                    await self._wait_session_updates(session_id)
                except Exception:
                    logger.debug("Waiting for session updates failed", exc_info=True)
                raise
            await self._wait_session_updates(session_id)
        finally:
            if self._prompt_cancel_events.get(session_id) is cancel_event:
                self._prompt_cancel_events.pop(session_id, None)
            self._update_failures.pop(session_id, None)
            if (
                permission_handler is not None
                and self._turn_permission_handlers.get(session_id) is permission_handler
            ):
                self._turn_permission_handlers.pop(session_id, None)
            if on_update is not None and handlers is not None:
                if on_update in handlers:
                    handlers.remove(on_update)
                if not handlers and self._update_handlers.get(session_id) is handlers:
                    self._update_handlers.pop(session_id, None)
        try:
            return msgspec.convert(raw, type=PromptResponse, strict=False)
        except (msgspec.ValidationError, TypeError, ValueError) as error:
            raise ACPTransportError(
                "Invalid session/prompt response from ACP agent"
            ) from error

    async def cancel(self, session_id: str) -> None:
        """Send the session/cancel notification and cancel pending permissions."""
        await self.initialize()
        cancel_event = self._prompt_cancel_events.get(session_id)
        if cancel_event is not None:
            cancel_event.set()
        await self._require_connection().notify(
            "session/cancel",
            msgspec.to_builtins(SessionCancelParams(session_id=session_id)),
        )

    async def close(self) -> None:  # noqa: C901
        """Close the connection, stop the child process, and release tasks."""
        for event in self._prompt_cancel_events.values():
            event.set()
        self._prompt_cancel_events.clear()
        dispatchers = tuple(self._update_dispatchers.values())
        self._update_dispatchers.clear()
        for dispatcher in dispatchers:
            await dispatcher.aclose(ACPTransportError("ACP client closed"))
        self._update_failures.clear()
        self._turn_permission_handlers.clear()
        self._update_handlers.clear()
        connection = self._connection
        self._connection = None
        self._external_connection = None
        if connection is not None:
            try:
                await connection.aclose()
            except Exception:
                logger.debug("ACP connection close failed", exc_info=True)
        process = self._process
        self._process = None
        if process is not None:
            try:
                if process.stdin is not None and not process.stdin.is_closing():
                    process.stdin.close()
                try:
                    await asyncio.wait_for(process.wait(), timeout=2.0)
                except TimeoutError:
                    process.terminate()
                    try:
                        await asyncio.wait_for(process.wait(), timeout=2.0)
                    except TimeoutError:
                        process.kill()
                        await process.wait()
            except ProcessLookupError:
                pass
        if self._stderr_task is not None:
            if not self._stderr_task.done():
                self._stderr_task.cancel()
            await asyncio.gather(self._stderr_task, return_exceptions=True)
            self._stderr_task = None
        self._initialized = False
        self._init_response = None

    async def __aenter__(self) -> ACPClient:
        try:
            await self.start()
            await self.initialize()
        except BaseException:
            await self.close()
            raise
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.close()

    def _require_connection(self) -> JsonRpcConnection:
        if self._connection is None:
            raise ACPTransportError("ACP client is not connected")
        return self._connection

    async def _handle_request(
        self,
        method: str,
        params: dict[str, Any] | None,
    ) -> Any:
        if method == "session/request_permission":
            return await self._request_permission(params)
        raise ACPError(METHOD_NOT_FOUND, f"Unknown client method {method!r}")

    async def _request_permission(  # noqa: C901
        self,
        params: dict[str, Any] | None,
    ) -> dict[str, Any]:
        try:
            request = msgspec.convert(
                params or {},
                type=RequestPermissionParams,
                strict=False,
            )
        except (msgspec.ValidationError, TypeError, ValueError) as error:
            raise ACPError(
                INVALID_PARAMS,
                f"Invalid permission request: {error}",
            ) from error
        handler = self._turn_permission_handlers.get(request.session_id)
        if handler is None:
            handler = self.permission_handler
        if handler is None:
            return {"outcome": {"outcome": PermissionOutcomeKind.CANCELLED}}
        cancel_event = self._prompt_cancel_events.get(request.session_id)
        if cancel_event is not None and cancel_event.is_set():
            return {"outcome": {"outcome": PermissionOutcomeKind.CANCELLED}}

        async def invoke_handler():
            selected = handler(request)
            if inspect.isawaitable(selected):
                selected = await selected
            return selected

        if cancel_event is None:
            try:
                selected = await invoke_handler()
            except ACPError:
                raise
            except Exception as error:
                raise ACPError(
                    INTERNAL_ERROR,
                    f"Permission handler failed: {error}",
                ) from error
            return self._permission_result(selected, request)

        handler_task = asyncio.create_task(invoke_handler())
        cancel_task = asyncio.create_task(cancel_event.wait())
        try:
            done, _ = await asyncio.wait(
                {handler_task, cancel_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if cancel_event.is_set() or handler_task not in done:
                return {"outcome": {"outcome": PermissionOutcomeKind.CANCELLED}}
            try:
                selected = handler_task.result()
            except ACPError:
                raise
            except Exception as error:
                raise ACPError(
                    INTERNAL_ERROR,
                    f"Permission handler failed: {error}",
                ) from error
            return self._permission_result(selected, request)
        finally:
            for task in (handler_task, cancel_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(
                handler_task,
                cancel_task,
                return_exceptions=True,
            )

    @staticmethod
    def _permission_result(
        selected: Any,
        request: RequestPermissionParams,
    ) -> dict[str, Any]:
        if selected is None:
            outcome = PermissionOutcome(outcome=PermissionOutcomeKind.CANCELLED)
            return msgspec.to_builtins(RequestPermissionResponse(outcome=outcome))
        if isinstance(selected, RequestPermissionResponse):
            return msgspec.to_builtins(selected)
        if isinstance(selected, PermissionOutcome):
            return msgspec.to_builtins(RequestPermissionResponse(outcome=selected))
        if isinstance(selected, str):
            offered = {option.option_id for option in request.options}
            if selected not in offered:
                raise ACPError(
                    INTERNAL_ERROR,
                    f"Permission handler selected unknown option {selected!r}",
                )
            outcome = PermissionOutcome(
                outcome=PermissionOutcomeKind.SELECTED,
                option_id=selected,
            )
            return msgspec.to_builtins(RequestPermissionResponse(outcome=outcome))
        raise ACPError(INTERNAL_ERROR, "Permission handler returned an invalid outcome")

    def _handle_notification(
        self,
        method: str,
        params: dict[str, Any] | None,
    ) -> None:
        if method != "session/update" or params is None:
            return
        session_id = params.get("sessionId")
        update = params.get("update")
        if not isinstance(session_id, str) or not isinstance(update, dict):
            return
        dispatcher = self._update_dispatchers.get(session_id)
        if dispatcher is None or dispatcher.done:
            dispatcher = _SessionUpdateDispatcher(self, session_id)
            self._update_dispatchers[session_id] = dispatcher
        dispatcher.enqueue(update)

    def _dispatcher_stopped(
        self,
        session_id: str,
        dispatcher: _SessionUpdateDispatcher,
        failure: BaseException,
    ) -> None:
        if self._update_dispatchers.get(session_id) is dispatcher:
            self._update_dispatchers.pop(session_id, None)
        self._update_failures.setdefault(session_id, failure)

    async def _deliver_update(
        self,
        session_id: str,
        update: dict[str, Any],
    ) -> None:
        callbacks = [
            *(() if self.update_handler is None else (self.update_handler,)),
            *self._update_handlers.get(session_id, ()),
        ]
        for callback in callbacks:
            try:
                result = callback(session_id, update)
                if inspect.isawaitable(result):
                    await result
            except asyncio.CancelledError:
                task = asyncio.current_task()
                if task is not None and task.cancelling():
                    raise
                logger.debug("ACP update handler was cancelled")
            except Exception:
                logger.exception("ACP update handler failed")

    async def _wait_session_updates(self, session_id: str) -> None:
        failure = self._update_failures.pop(session_id, None)
        if failure is not None:
            raise failure
        dispatcher = self._update_dispatchers.get(session_id)
        if dispatcher is None:
            return
        if dispatcher.done:
            raise dispatcher.failure
        await dispatcher.barrier()


__all__ = ["ACPClient", "PermissionHandler", "UpdateHandler"]
