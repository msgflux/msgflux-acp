"""ACP v1 wire types and constants."""

from __future__ import annotations

from typing import Any

import msgspec

ACP_PROTOCOL_VERSION = 1
ACP_VERSION_SUPPORTED = (1,)
ACP_AGENT_METHODS = frozenset(
    {
        "initialize",
        "authenticate",
        "session/new",
        "session/load",
        "session/list",
        "session/resume",
        "session/close",
        "session/delete",
        "session/prompt",
        "session/cancel",
        "session/set_mode",
        "session/set_model",
        "session/set_config_option",
        "session/set_title",
        "session/options",
        "logout",
        "auth/status",
    }
)
ACP_CLIENT_METHODS = frozenset(
    {
        "session/update",
        "session/request_permission",
        "fs/read_text_file",
        "fs/write_text_file",
        "terminal/create",
        "terminal/output",
        "terminal/wait_for_exit",
        "terminal/kill",
        "terminal/release",
    }
)


class StopReason:
    END_TURN = "end_turn"
    MAX_TOKENS = "max_tokens"
    MAX_TURN_REQUESTS = "max_turn_requests"
    REFUSAL = "refusal"
    CANCELLED = "cancelled"


class ToolKind:
    READ = "read"
    EDIT = "edit"
    DELETE = "delete"
    MOVE = "move"
    SEARCH = "search"
    EXECUTE = "execute"
    THINK = "think"
    FETCH = "fetch"
    SWITCH_MODE = "switch_mode"
    OTHER = "other"


class ToolCallStatus:
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


class PermissionOptionKind:
    ALLOW_ONCE = "allow_once"
    ALLOW_ALWAYS = "allow_always"
    REJECT_ONCE = "reject_once"
    REJECT_ALWAYS = "reject_always"


class PermissionOutcomeKind:
    SELECTED = "selected"
    CANCELLED = "cancelled"


def wire(value: Any) -> Any:
    """Return JSON-ready builtins for one msgspec or plain Python value."""
    return msgspec.json.decode(msgspec.json.encode(value))


class Implementation(msgspec.Struct, rename="camel", omit_defaults=True):
    """Agent or client implementation identity."""

    name: str
    version: str
    title: str | None = None


class PromptCapabilities(msgspec.Struct, rename="camel", omit_defaults=True):
    """Optional prompt content capabilities advertised by an Agent."""

    image: bool = False
    audio: bool = False
    embedded_context: bool = False


class McpCapabilities(msgspec.Struct, rename="camel", omit_defaults=True):
    """Optional MCP transports advertised by an Agent."""

    http: bool = False
    sse: bool = False


class AgentCapabilities(msgspec.Struct, rename="camel", omit_defaults=True):
    """ACP capabilities implemented by an Agent."""

    load_session: bool = False
    prompt_capabilities: PromptCapabilities | None = None
    mcp_capabilities: McpCapabilities | None = None
    session_capabilities: dict[str, Any] | None = None


class FileSystemCapabilities(msgspec.Struct, rename="camel", omit_defaults=True):
    """Client filesystem methods advertised to an Agent."""

    read_text_file: bool = False
    write_text_file: bool = False


class ClientCapabilities(msgspec.Struct, rename="camel", omit_defaults=True):
    """Capabilities advertised by an ACP client during initialize."""

    fs: FileSystemCapabilities | None = None
    terminal: bool = False
    auth: dict[str, Any] | None = None


class AuthMethod(msgspec.Struct, rename="camel", omit_defaults=True):
    """Authentication method advertised by an Agent."""

    id: str
    name: str
    description: str | None = None
    type: str | None = None
    args: list[str] | None = None
    env: dict[str, str] | None = None


class InitializeRequest(msgspec.Struct, rename="camel", omit_defaults=True):
    """Parameters for the initialize request."""

    protocol_version: int
    client_capabilities: ClientCapabilities | None = None
    client_info: Implementation | None = None


class InitializeResponse(msgspec.Struct, rename="camel", omit_defaults=True):
    """Result of the initialize request."""

    protocol_version: int
    agent_capabilities: AgentCapabilities
    auth_methods: list[AuthMethod]
    agent_info: Implementation | None = None


class AuthenticateRequest(msgspec.Struct, rename="camel", omit_defaults=True):
    """Parameters for authenticate."""

    method_id: str


class TextContentBlock(
    msgspec.Struct,
    tag="text",
    tag_field="type",
    rename="camel",
    omit_defaults=True,
):
    """Plain text content block."""

    text: str


class ImageContentBlock(
    msgspec.Struct,
    tag="image",
    tag_field="type",
    rename="camel",
    omit_defaults=True,
):
    """Base64 image content block."""

    data: str
    mime_type: str
    uri: str | None = None


class AudioContentBlock(
    msgspec.Struct,
    tag="audio",
    tag_field="type",
    rename="camel",
    omit_defaults=True,
):
    """Base64 audio content block."""

    data: str
    mime_type: str


class ResourceLinkContentBlock(
    msgspec.Struct,
    tag="resource_link",
    tag_field="type",
    rename="camel",
    omit_defaults=True,
):
    """Link to a resource available to the client or workspace."""

    uri: str
    name: str
    title: str | None = None
    description: str | None = None
    mime_type: str | None = None
    size: int | None = None


class ResourceContentBlock(
    msgspec.Struct,
    tag="resource",
    tag_field="type",
    rename="camel",
    omit_defaults=True,
):
    """Embedded resource content block."""

    resource: dict[str, Any]


ContentBlock = (
    TextContentBlock
    | ImageContentBlock
    | AudioContentBlock
    | ResourceLinkContentBlock
    | ResourceContentBlock
)


class SessionNewRequest(msgspec.Struct, rename="camel", omit_defaults=True):
    """Parameters for session/new."""

    cwd: str
    mcp_servers: list[dict[str, Any]]


class SessionNewResponse(msgspec.Struct, rename="camel", omit_defaults=True):
    """Result of session/new."""

    session_id: str
    modes: dict[str, Any] | None = None


class SessionPromptRequest(msgspec.Struct, rename="camel", omit_defaults=True):
    """Parameters for session/prompt."""

    session_id: str
    prompt: list[ContentBlock]


class PromptResponse(msgspec.Struct, rename="camel", omit_defaults=True):
    """Result of session/prompt."""

    stop_reason: str


class SessionCancelParams(msgspec.Struct, rename="camel", omit_defaults=True):
    """Parameters for the session/cancel notification."""

    session_id: str


class TextResourceContents(msgspec.Struct, rename="camel", omit_defaults=True):
    """Text contents of an embedded ACP resource."""

    uri: str
    text: str
    mime_type: str | None = None


class BlobResourceContents(msgspec.Struct, rename="camel", omit_defaults=True):
    """Base64 contents of an embedded ACP resource."""

    uri: str
    blob: str
    mime_type: str | None = None


class AgentMessageChunk(
    msgspec.Struct, rename="camel", omit_defaults=True, kw_only=True
):
    """Streamed assistant message chunk."""

    content: ContentBlock
    message_id: str | None = None
    session_update: str


class AgentThoughtChunk(
    msgspec.Struct, rename="camel", omit_defaults=True, kw_only=True
):
    """Streamed assistant reasoning chunk."""

    content: ContentBlock
    message_id: str | None = None
    session_update: str


class UserMessageChunk(
    msgspec.Struct, rename="camel", omit_defaults=True, kw_only=True
):
    """Streamed user message chunk, used when replaying history."""

    content: ContentBlock
    message_id: str | None = None
    session_update: str


class ToolCallLocation(msgspec.Struct, rename="camel", omit_defaults=True):
    """Workspace location associated with a tool call."""

    path: str
    line: int | None = None


class ToolCall(msgspec.Struct, rename="camel", omit_defaults=True, kw_only=True):
    """Creation payload for one ACP tool call."""

    tool_call_id: str
    title: str
    name: str | None = None
    kind: str | None = None
    status: str | None = None
    content: list[Any] | None = None
    locations: list[ToolCallLocation] | None = None
    raw_input: Any = None
    raw_output: Any = None
    session_update: str


class ToolCallUpdateData(msgspec.Struct, rename="camel", omit_defaults=True):
    """Tool call fields embedded in permission requests (no sessionUpdate)."""

    tool_call_id: str
    title: str | None = None
    name: str | None = None
    kind: str | None = None
    status: str | None = None
    content: list[Any] | None = None
    locations: list[ToolCallLocation] | None = None
    raw_input: Any = None
    raw_output: Any = None


class ToolCallUpdate(msgspec.Struct, rename="camel", omit_defaults=True, kw_only=True):
    """Update payload for one existing ACP tool call."""

    tool_call_id: str
    title: str | None = None
    name: str | None = None
    kind: str | None = None
    status: str | None = None
    content: list[Any] | None = None
    locations: list[ToolCallLocation] | None = None
    raw_input: Any = None
    raw_output: Any = None
    session_update: str


class PlanEntry(msgspec.Struct, rename="camel", omit_defaults=True):
    """One entry in an Agent plan update."""

    content: str
    priority: str
    status: str


class PlanUpdate(msgspec.Struct, rename="camel", omit_defaults=True, kw_only=True):
    """Plan notification payload."""

    entries: list[PlanEntry]
    session_update: str


class PermissionOption(msgspec.Struct, rename="camel", omit_defaults=True):
    """One choice offered in a permission request."""

    option_id: str
    name: str
    kind: str


class RequestPermissionParams(msgspec.Struct, rename="camel", omit_defaults=True):
    """Parameters for session/request_permission."""

    session_id: str
    tool_call: ToolCallUpdateData
    options: list[PermissionOption]


class PermissionOutcome(msgspec.Struct, rename="camel", omit_defaults=True):
    """Selected or cancelled permission outcome."""

    outcome: str
    option_id: str | None = None


class RequestPermissionResponse(msgspec.Struct, rename="camel", omit_defaults=True):
    """Result of session/request_permission."""

    outcome: PermissionOutcome


class SessionUpdateParams(msgspec.Struct, rename="camel", omit_defaults=True):
    """Parameters for a session/update notification."""

    session_id: str
    update: Any


class FsReadTextFileRequest(msgspec.Struct, rename="camel", omit_defaults=True):
    """Parameters for fs/read_text_file."""

    session_id: str
    path: str
    line: int | None = None
    limit: int | None = None


class FsWriteTextFileRequest(msgspec.Struct, rename="camel", omit_defaults=True):
    """Parameters for fs/write_text_file."""

    session_id: str
    path: str
    content: str


__all__ = [
    "ACP_AGENT_METHODS",
    "ACP_CLIENT_METHODS",
    "ACP_PROTOCOL_VERSION",
    "ACP_VERSION_SUPPORTED",
    "AgentCapabilities",
    "AgentMessageChunk",
    "AgentThoughtChunk",
    "AudioContentBlock",
    "AuthMethod",
    "AuthenticateRequest",
    "BlobResourceContents",
    "ClientCapabilities",
    "ContentBlock",
    "FileSystemCapabilities",
    "FsReadTextFileRequest",
    "FsWriteTextFileRequest",
    "ImageContentBlock",
    "Implementation",
    "InitializeRequest",
    "InitializeResponse",
    "McpCapabilities",
    "PermissionOption",
    "PermissionOptionKind",
    "PermissionOutcome",
    "PermissionOutcomeKind",
    "PlanEntry",
    "PlanUpdate",
    "PromptCapabilities",
    "PromptResponse",
    "RequestPermissionParams",
    "RequestPermissionResponse",
    "ResourceContentBlock",
    "ResourceLinkContentBlock",
    "SessionCancelParams",
    "SessionNewRequest",
    "SessionNewResponse",
    "SessionPromptRequest",
    "SessionUpdateParams",
    "StopReason",
    "TextContentBlock",
    "TextResourceContents",
    "ToolCall",
    "ToolCallLocation",
    "ToolCallStatus",
    "ToolCallUpdate",
    "ToolCallUpdateData",
    "ToolKind",
    "UserMessageChunk",
    "wire",
]
