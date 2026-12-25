"""JSON-RPC 2.0 envelopes and NDJSON helpers for ACP stdio."""

from __future__ import annotations

from typing import Any

import msgspec

from msgflux_acp.protocols.acp.errors import (
    INVALID_REQUEST,
    PARSE_ERROR,
    ACPError,
    ACPRequestError,
    ACPTransportError,
)

JSONRPC_VERSION = "2.0"


class JsonRpcError(msgspec.Struct, rename="camel", omit_defaults=True):
    """JSON-RPC error object."""

    code: int
    message: str
    data: Any = None


class JsonRpcRequest(msgspec.Struct, frozen=True):
    """Decoded JSON-RPC request."""

    id: int | str | None
    method: str
    params: dict[str, Any] | None = None


class JsonRpcNotification(msgspec.Struct, frozen=True):
    """Decoded JSON-RPC notification."""

    method: str
    params: dict[str, Any] | None = None


class JsonRpcResponse(msgspec.Struct, frozen=True):
    """Decoded JSON-RPC response."""

    id: int | str | None
    result: Any = None
    error: JsonRpcError | None = None


def encode_json(value: Any) -> bytes:
    """Encode one JSON value as UTF-8 bytes."""
    return msgspec.json.encode(value)


def encode_line(value: Any) -> bytes:
    """Encode one JSON-RPC message as an NDJSON frame."""
    body = msgspec.json.encode(value)
    if b"\n" in body or b"\r" in body:
        raise ValueError("JSON-RPC frame must not contain raw newlines")
    return body + b"\n"


def decode_json(raw: bytes | str) -> Any:
    """Decode one JSON value or raise ACPTransportError."""
    try:
        return msgspec.json.decode(raw)
    except (msgspec.DecodeError, msgspec.ValidationError) as error:
        raise ACPTransportError("Invalid JSON payload") from error


def rpc_request(
    method: str,
    params: Any = None,
    *,
    request_id: int | str | None = None,
) -> dict[str, Any]:
    """Build a JSON-RPC request object."""
    payload: dict[str, Any] = {
        "jsonrpc": JSONRPC_VERSION,
        "id": request_id,
        "method": method,
    }
    if params is not None:
        payload["params"] = params
    return payload


def rpc_notification(method: str, params: Any = None) -> dict[str, Any]:
    """Build a JSON-RPC notification object."""
    payload: dict[str, Any] = {"jsonrpc": JSONRPC_VERSION, "method": method}
    if params is not None:
        payload["params"] = params
    return payload


def rpc_result(request_id: int | str | None, result: Any) -> dict[str, Any]:
    """Build a JSON-RPC success response."""
    return {"jsonrpc": JSONRPC_VERSION, "id": request_id, "result": result}


def rpc_error(
    request_id: int | str | None,
    error: ACPError | JsonRpcError,
) -> dict[str, Any]:
    """Build a JSON-RPC error response."""
    if isinstance(error, ACPError):
        body = JsonRpcError(error.code, error.message, error.data)
    else:
        body = error
    return {"jsonrpc": JSONRPC_VERSION, "id": request_id, "error": body}


def _valid_id(value: Any) -> bool:
    return value is None or (
        isinstance(value, (str, int)) and not isinstance(value, bool)
    )


def _invalid_envelope(
    message: str,
    data: Any = None,
    *,
    is_response: bool = False,
) -> ACPError:
    request_id = None
    if isinstance(data, dict) and "id" in data and _valid_id(data.get("id")):
        request_id = data["id"]
    return ACPError(
        INVALID_REQUEST,
        message,
        request_id=request_id,
        is_response=is_response,
    )


def decode_message(  # noqa: C901
    raw: bytes | str,
) -> JsonRpcRequest | JsonRpcNotification | JsonRpcResponse:
    """Decode one NDJSON frame into an ACP JSON-RPC message.

    Raises ``ACPError(PARSE_ERROR)`` for malformed JSON and
    ``ACPError(INVALID_REQUEST)`` for invalid JSON-RPC envelopes. Detected
    request/response IDs are attached to the error for JSON-RPC bookkeeping.
    """
    try:
        data = msgspec.json.decode(raw)
    except (msgspec.DecodeError, msgspec.ValidationError) as error:
        raise ACPError(PARSE_ERROR) from error
    if not isinstance(data, dict):
        raise ACPError(INVALID_REQUEST, "JSON-RPC message must be an object")
    has_method = "method" in data
    response_like = not has_method and any(
        key in data for key in ("result", "error", "id")
    )
    if data.get("jsonrpc") != JSONRPC_VERSION:
        raise _invalid_envelope(
            "JSON-RPC version must be '2.0'",
            data,
            is_response=response_like,
        )

    if has_method:
        method = data.get("method")
        if not isinstance(method, str) or not method:
            raise _invalid_envelope("JSON-RPC method must be a string", data)
        params = data.get("params")
        if params is not None and not isinstance(params, dict):
            raise _invalid_envelope("ACP params must be an object or null", data)
        if "id" in data:
            request_id = data.get("id")
            if not _valid_id(request_id):
                raise ACPError(INVALID_REQUEST, "JSON-RPC id must be string or int")
            return JsonRpcRequest(request_id, method, params)
        return JsonRpcNotification(method, params)

    if response_like:
        if "id" not in data:
            raise _invalid_envelope(
                "JSON-RPC response requires an id",
                data,
                is_response=True,
            )
        request_id = data.get("id")
        if not _valid_id(request_id):
            raise ACPError(
                INVALID_REQUEST,
                "JSON-RPC id must be string or int",
                is_response=True,
            )
        if "error" in data and data.get("error") is not None:
            error_payload = data.get("error")
            if not isinstance(error_payload, dict):
                raise ACPError(
                    INVALID_REQUEST,
                    "JSON-RPC error must be an object",
                    request_id=request_id,
                    is_response=True,
                )
            try:
                error = msgspec.convert(error_payload, type=JsonRpcError, strict=False)
            except (msgspec.ValidationError, TypeError, ValueError) as exc:
                raise ACPError(
                    INVALID_REQUEST,
                    "Invalid JSON-RPC error object",
                    request_id=request_id,
                    is_response=True,
                ) from exc
            return JsonRpcResponse(request_id, error=error)
        if "error" in data:
            raise ACPError(
                INVALID_REQUEST,
                "JSON-RPC error must be an object",
                request_id=request_id,
                is_response=True,
            )
        if "result" not in data:
            raise ACPError(
                INVALID_REQUEST,
                "Invalid JSON-RPC response",
                request_id=request_id,
                is_response=True,
            )
        return JsonRpcResponse(request_id, result=data.get("result"))
    raise ACPError(INVALID_REQUEST, "Invalid JSON-RPC message shape")


def parse_rpc_response(payload: Any) -> Any:
    """Validate and extract the result from a decoded JSON-RPC response."""
    if not isinstance(payload, dict):
        raise ACPTransportError("Invalid JSON-RPC response from ACP peer")
    if payload.get("error") is not None:
        error = payload["error"]
        if not isinstance(error, dict):
            raise ACPTransportError("Invalid JSON-RPC error response")
        code = error.get("code")
        message = error.get("message")
        if (
            not isinstance(code, int)
            or isinstance(code, bool)
            or not isinstance(message, str)
        ):
            raise ACPTransportError("Invalid JSON-RPC error response")
        raise ACPRequestError(code, message, error.get("data"))
    if "result" not in payload:
        raise ACPTransportError("JSON-RPC response did not contain result")
    return payload["result"]


__all__ = [
    "JSONRPC_VERSION",
    "JsonRpcError",
    "JsonRpcNotification",
    "JsonRpcRequest",
    "JsonRpcResponse",
    "decode_json",
    "decode_message",
    "encode_json",
    "encode_line",
    "parse_rpc_response",
    "rpc_error",
    "rpc_notification",
    "rpc_request",
    "rpc_result",
]
