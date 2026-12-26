"""Agent Client Protocol (ACP) integration for msgflux."""

from __future__ import annotations

from importlib import import_module

from msgflux_acp.version import __version__

_LAZY_IMPORTS = {
    "ACP_AGENT_METHODS": ("msgflux_acp.protocols.acp.types", "ACP_AGENT_METHODS"),
    "ACP_CLIENT_METHODS": ("msgflux_acp.protocols.acp.types", "ACP_CLIENT_METHODS"),
    "ACP_PROTOCOL_VERSION": (
        "msgflux_acp.protocols.acp.types",
        "ACP_PROTOCOL_VERSION",
    ),
    "ACPAgent": ("msgflux_acp.protocols.acp.tool", "ACPAgent"),
    "ACPAgentServer": ("msgflux_acp.protocols.acp.server", "ACPAgentServer"),
    "ACPClient": ("msgflux_acp.protocols.acp.client", "ACPClient"),
    "ACPCancelledError": (
        "msgflux_acp.protocols.acp.errors",
        "ACPCancelledError",
    ),
    "ACPError": ("msgflux_acp.protocols.acp.errors", "ACPError"),
    "ACPRequestError": ("msgflux_acp.protocols.acp.errors", "ACPRequestError"),
    "ACPTransportError": ("msgflux_acp.protocols.acp.errors", "ACPTransportError"),
    "serve_stdio": ("msgflux_acp.protocols.acp.server", "serve_stdio"),
}

__all__ = [
    "ACP_AGENT_METHODS",
    "ACP_CLIENT_METHODS",
    "ACP_PROTOCOL_VERSION",
    "ACPAgent",
    "ACPAgentServer",
    "ACPCancelledError",
    "ACPClient",
    "ACPError",
    "ACPRequestError",
    "ACPTransportError",
    "__version__",
    "serve_stdio",
]


def __getattr__(name: str):
    target = _LAZY_IMPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
