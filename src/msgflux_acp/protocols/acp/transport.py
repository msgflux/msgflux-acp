"""Bidirectional NDJSON JSON-RPC connection for ACP."""

from __future__ import annotations

import asyncio
import inspect
import logging
import sys
import threading
from collections.abc import Callable
from typing import Any, Protocol

import msgspec

from msgflux_acp.protocols.acp.codec import (
    JsonRpcNotification,
    JsonRpcRequest,
    JsonRpcResponse,
    decode_message,
    encode_line,
    rpc_error,
    rpc_notification,
    rpc_request,
    rpc_result,
)
from msgflux_acp.protocols.acp.errors import (
    INTERNAL_ERROR,
    METHOD_NOT_FOUND,
    PARSE_ERROR,
    ACPError,
    ACPRequestError,
    ACPTransportError,
)

logger = logging.getLogger("msgflux_acp")


class LineReader(Protocol):
    """Reader exposing asynchronous newline-delimited reads."""

    async def readline(self) -> bytes: ...


class LineWriter(Protocol):
    """Writer accepting one complete NDJSON frame."""

    def write(self, data: bytes) -> None: ...

    async def drain(self) -> None: ...


class ThreadedLineReader:
    """Adapt a blocking binary stdin-like stream using a daemon reader thread."""

    def __init__(
        self,
        stream: Any,
        *,
        max_line_bytes: int | None = None,
    ) -> None:
        if max_line_bytes is not None and (
            isinstance(max_line_bytes, bool)
            or not isinstance(max_line_bytes, int)
            or max_line_bytes <= 0
        ):
            raise ValueError("`max_line_bytes` must be a positive integer or None")
        self._stream = stream
        self._max_line_bytes = max_line_bytes
        self._queue: asyncio.Queue[bytes | BaseException] | None = None
        self._thread: threading.Thread | None = None

    def _read_one(self) -> bytes:
        if self._max_line_bytes is None:
            return self._stream.readline()
        line = self._stream.readline(self._max_line_bytes + 1)
        if len(line) > self._max_line_bytes or (
            line and len(line) == self._max_line_bytes and not line.endswith(b"\n")
        ):
            raise ValueError("ACP input line exceeds maximum configured size")
        return line

    def _worker(self, loop: asyncio.AbstractEventLoop, queue: asyncio.Queue) -> None:
        try:
            while True:
                line = self._read_one()
                loop.call_soon_threadsafe(queue.put_nowait, line)
                if not line:
                    return
        except BaseException as error:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, error)
            except RuntimeError:
                pass

    async def readline(self) -> bytes:
        if self._queue is None:
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue[bytes | BaseException] = asyncio.Queue()
            self._queue = queue
            self._thread = threading.Thread(
                target=self._worker,
                args=(loop, queue),
                daemon=True,
                name="msgflux-acp-stdio-reader",
            )
            self._thread.start()
        item = await self._queue.get()
        if isinstance(item, BaseException):
            raise item
        return item


class FlushingLineWriter:
    """Adapt a binary stdout-like stream for asyncio writes."""

    def __init__(self, stream: Any) -> None:
        self._stream = stream

    def write(self, data: bytes) -> None:
        self._stream.write(data)

    async def drain(self) -> None:
        self._stream.flush()


def stdio_streams(
    *,
    input_stream: Any = None,
    output_stream: Any = None,
    max_line_bytes: int | None = None,
) -> tuple[ThreadedLineReader, FlushingLineWriter]:
    """Return blocking stdio adapters for the ACP protocol streams."""
    if input_stream is None:
        input_stream = getattr(sys.stdin, "buffer", sys.stdin)
    if output_stream is None:
        output_stream = getattr(sys.stdout, "buffer", sys.stdout)
    return (
        ThreadedLineReader(input_stream, max_line_bytes=max_line_bytes),
        FlushingLineWriter(output_stream),
    )


RequestHandler = Callable[[str, dict[str, Any] | None], Any]
NotificationHandler = Callable[[str, dict[str, Any] | None], Any]


class JsonRpcConnection:
    """Bidirectional concurrent JSON-RPC 2.0 connection over NDJSON lines."""

    def __init__(
        self,
        reader: LineReader,
        writer: LineWriter,
        *,
        on_request: RequestHandler | None = None,
        on_notification: NotificationHandler | None = None,
    ) -> None:
        self._reader = reader
        self._writer = writer
        self._on_request = on_request
        self._on_notification = on_notification
        self._write_lock = asyncio.Lock()
        self._pending: dict[tuple[type, Any], asyncio.Future[Any]] = {}
        self._request_tasks: set[asyncio.Task[Any]] = set()
        self._inbox: asyncio.Queue[JsonRpcNotification | JsonRpcResponse | None] = (
            asyncio.Queue()
        )
        self._next_request_id = 1
        self._reader_task: asyncio.Task[Any] | None = None
        self._notification_task: asyncio.Task[Any] | None = None
        self._closed = False
        self._closing = asyncio.Event()

    def set_handlers(
        self,
        *,
        on_request: RequestHandler | None = None,
        on_notification: NotificationHandler | None = None,
    ) -> None:
        """Install or replace request and notification handlers."""
        self._on_request = on_request
        self._on_notification = on_notification

    @property
    def closed(self) -> bool:
        return self._closed

    async def start(self) -> None:
        """Start the receive and notification worker tasks."""
        if self._reader_task is not None:
            return
        self._notification_task = asyncio.create_task(self._notification_worker())
        self._reader_task = asyncio.create_task(self._read_loop())

    async def wait_closed(self) -> None:
        """Wait until the input stream reaches EOF or the connection closes."""
        if self._reader_task is not None:
            await asyncio.gather(self._reader_task, return_exceptions=True)
        else:
            await self._closing.wait()

    async def aclose(self) -> None:
        """Stop background work and fail pending requests."""
        if self._closed and self._reader_task is None:
            return
        self._closed = True
        current = asyncio.current_task()
        if self._reader_task is not None and self._reader_task is not current:
            if not self._reader_task.done():
                self._reader_task.cancel()
            await asyncio.gather(self._reader_task, return_exceptions=True)
        self._inbox.put_nowait(None)
        tasks = [task for task in self._request_tasks if task is not current]
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        if (
            self._notification_task is not None
            and self._notification_task is not current
        ):
            if not self._notification_task.done():
                self._notification_task.cancel()
            await asyncio.gather(self._notification_task, return_exceptions=True)
        self._fail_pending(ACPTransportError("ACP connection closed"))
        self._closing.set()

    def _fail_pending(self, error: BaseException) -> None:
        for future in tuple(self._pending.values()):
            if not future.done():
                future.set_exception(error)
        self._pending.clear()

    def _fail_pending_id(
        self,
        request_id: int | str | None,
        error: BaseException,
    ) -> None:
        key = (type(request_id), request_id)
        future = self._pending.pop(key, None)
        if future is not None and not future.done():
            future.set_exception(error)

    async def _send(self, message: dict[str, Any]) -> None:
        if self._closed:
            raise ACPTransportError("ACP connection is closed")
        try:
            frame = encode_line(message)
        except (
            TypeError,
            ValueError,
            msgspec.EncodeError,
            msgspec.ValidationError,
        ) as error:
            raise ACPTransportError("Could not encode ACP message") from error
        async with self._write_lock:
            if self._closed:
                raise ACPTransportError("ACP connection is closed")
            try:
                self._writer.write(frame)
                await self._writer.drain()
            except (BrokenPipeError, ConnectionError, OSError) as error:
                raise ACPTransportError("Could not write ACP message") from error

    async def notify(self, method: str, params: Any = None) -> None:
        """Send one JSON-RPC notification."""
        await self._send(rpc_notification(method, params))

    async def request(
        self,
        method: str,
        params: Any = None,
        *,
        timeout: float | None = None,
    ) -> Any:
        """Send a JSON-RPC request and await its response."""
        if self._closed:
            raise ACPTransportError("ACP connection is closed")
        request_id = self._next_request_id
        self._next_request_id += 1
        key = (type(request_id), request_id)
        loop = asyncio.get_running_loop()
        future: asyncio.Future[Any] = loop.create_future()
        self._pending[key] = future
        try:
            await self._send(rpc_request(method, params, request_id=request_id))
            if timeout is None:
                return await future
            try:
                return await asyncio.wait_for(future, timeout)
            except TimeoutError as error:
                raise ACPTransportError(f"ACP request {method!r} timed out") from error
        finally:
            self._pending.pop(key, None)

    async def _read_loop(self) -> None:  # noqa: C901
        try:
            while not self._closed:
                try:
                    raw = await self._reader.readline()
                except (ValueError, OSError) as error:
                    await self._safe_error_response(
                        None,
                        ACPError(PARSE_ERROR, str(error)),
                    )
                    break
                if not raw:
                    break
                if isinstance(raw, str):
                    raw = raw.encode("utf-8")
                if not raw.strip():
                    continue
                try:
                    message = decode_message(raw)
                except ACPError as error:
                    if error.is_response:
                        if error.request_id is not None:
                            self._fail_pending_id(
                                error.request_id,
                                ACPTransportError(
                                    f"Invalid ACP response: {error.message}"
                                ),
                            )
                        else:
                            logger.debug("Ignoring malformed ACP response: %s", error)
                        continue
                    await self._safe_error_response(error.request_id, error)
                    continue
                except ACPTransportError as error:
                    await self._safe_error_response(
                        None, ACPError(PARSE_ERROR, str(error))
                    )
                    continue
                if isinstance(message, JsonRpcRequest):
                    self._spawn_request(message)
                else:
                    # Keep responses behind earlier notifications so a request
                    # cannot complete before its session updates are delivered.
                    self._inbox.put_nowait(message)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("ACP read loop failed")
        finally:
            self._closed = True
            self._closing.set()
            self._inbox.put_nowait(None)
            self._fail_pending(ACPTransportError("ACP stream closed"))

    async def _safe_error_response(
        self,
        request_id: int | str | None,
        error: ACPError,
    ) -> None:
        try:
            await self._send(rpc_error(request_id, error))
        except ACPTransportError:
            pass

    def _spawn_request(self, request: JsonRpcRequest) -> None:
        task = asyncio.create_task(self._handle_request(request))
        self._request_tasks.add(task)
        task.add_done_callback(self._request_tasks.discard)

    async def _handle_request(self, request: JsonRpcRequest) -> None:
        handler = self._on_request
        try:
            if handler is None:
                raise ACPError(METHOD_NOT_FOUND, f"Unknown method {request.method!r}")
            result = handler(request.method, request.params)
            if inspect.isawaitable(result):
                result = await result
            if result is None:
                result = {}
            await self._send(rpc_result(request.id, result))
        except ACPError as error:
            await self._safe_error_response(request.id, error)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("ACP request handler failed for %s", request.method)
            await self._safe_error_response(
                request.id,
                ACPError(INTERNAL_ERROR, "Internal error"),
            )

    async def _notification_worker(self) -> None:
        while True:
            message = await self._inbox.get()
            if message is None:
                return
            if isinstance(message, JsonRpcResponse):
                self._handle_response(message)
                continue
            handler = self._on_notification
            if handler is None:
                continue
            try:
                result = handler(message.method, message.params)
                if inspect.isawaitable(result):
                    await result
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(
                    "ACP notification handler failed for %s",
                    message.method,
                )

    def _handle_response(self, response: JsonRpcResponse) -> None:
        key = (type(response.id), response.id)
        future = self._pending.get(key)
        if future is None or future.done():
            return
        if response.error is not None:
            error = response.error
            future.set_exception(ACPRequestError(error.code, error.message, error.data))
            return
        future.set_result(response.result)


__all__ = [
    "FlushingLineWriter",
    "JsonRpcConnection",
    "LineReader",
    "LineWriter",
    "ThreadedLineReader",
    "stdio_streams",
]
