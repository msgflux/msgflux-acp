"""ACP and JSON-RPC error definitions."""

from __future__ import annotations

from typing import Any

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
REQUEST_CANCELLED = -32800
AUTH_REQUIRED = -32000
RESOURCE_NOT_FOUND = -32002

DEFAULT_MESSAGES: dict[int, str] = {
    PARSE_ERROR: "Parse error",
    INVALID_REQUEST: "Invalid Request",
    METHOD_NOT_FOUND: "Method not found",
    INVALID_PARAMS: "Invalid params",
    INTERNAL_ERROR: "Internal error",
    REQUEST_CANCELLED: "Request cancelled",
    AUTH_REQUIRED: "Authentication required",
    RESOURCE_NOT_FOUND: "Resource not found",
}


class ACPError(Exception):
    """Base ACP protocol error carried by a JSON-RPC error response."""

    def __init__(
        self,
        code: int,
        message: str | None = None,
        data: Any = None,
        *,
        request_id: int | str | None = None,
        is_response: bool = False,
    ) -> None:
        if not isinstance(code, int) or isinstance(code, bool):
            raise TypeError("`code` must be an integer")
        if message is None:
            message = DEFAULT_MESSAGES.get(code, "ACP error")
        if not isinstance(message, str):
            raise TypeError("`message` must be a string")
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data
        self.request_id = request_id
        self.is_response = is_response


class ACPRequestError(ACPError):
    """JSON-RPC error returned by a remote ACP peer."""


class ACPCancelledError(ACPError):
    """Request or operation was cancelled."""

    def __init__(self, message: str = "Request cancelled", data: Any = None) -> None:
        super().__init__(REQUEST_CANCELLED, message, data)


class ACPTransportError(Exception):
    """ACP transport, framing, or connection failure."""


__all__ = [
    "AUTH_REQUIRED",
    "DEFAULT_MESSAGES",
    "INTERNAL_ERROR",
    "INVALID_PARAMS",
    "INVALID_REQUEST",
    "METHOD_NOT_FOUND",
    "PARSE_ERROR",
    "REQUEST_CANCELLED",
    "RESOURCE_NOT_FOUND",
    "ACPCancelledError",
    "ACPError",
    "ACPRequestError",
    "ACPTransportError",
]
