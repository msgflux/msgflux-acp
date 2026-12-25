"""Console entry point for the msgflux-acp stdio server."""

from __future__ import annotations

import argparse
import asyncio
import inspect
import os
import sys
from pathlib import Path

from msgflux_acp import __version__


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="msgflux-acp",
        description=(
            "Serve a msgflux Agent over the Agent Client Protocol (ACP v1 stdio)."
        ),
    )
    parser.add_argument("--version", action="version", version=__version__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--config",
        type=Path,
        help="Path to a msgflux local service TOML manifest.",
    )
    source.add_argument(
        "--factory",
        help=(
            "Agent factory in module:attribute form "
            "(ServiceThread -> AgentSession/Agent)."
        ),
    )
    parser.add_argument(
        "--agent-id",
        help=(
            "Registered agent id to serve with --factory or to override the "
            "manifest default."
        ),
    )
    parser.add_argument(
        "--runtime-dir",
        type=Path,
        default=Path.home() / ".msgflux" / "runtime",
        help="Persistent service state directory (default: ~/.msgflux/runtime).",
    )
    parser.add_argument(
        "--cwd",
        type=Path,
        default=Path.cwd(),
        help="Working directory for loading --factory (default: current directory).",
    )
    parser.add_argument(
        "--no-permissions",
        action="store_true",
        help="Run tools without ACP session/request_permission prompts.",
    )
    parser.add_argument(
        "--max-text-chunk-bytes",
        type=int,
        default=48 * 1024,
        help="Maximum JSON-escaped text bytes per agent message chunk.",
    )
    parser.add_argument(
        "--max-payload-bytes",
        type=int,
        default=16 * 1024,
        help="Maximum JSON-encoded bytes retained in tool raw input/output.",
    )
    parser.add_argument(
        "--max-line-bytes",
        type=int,
        default=4 * 1024 * 1024,
        help="Maximum accepted ACP input line size in bytes.",
    )
    parser.add_argument(
        "--event-buffer-limit",
        type=int,
        default=10_000,
        help="Maximum queued service watcher events per ACP turn.",
    )
    return parser


def _load_factory(factory_path: str, cwd: Path):
    from msgflux.utils.imports import (  # noqa: PLC0415
        _factory_import_root,
        load_factory,
    )

    with _factory_import_root(cwd):
        return load_factory(factory_path)


async def _adapt_custom_factory(factory, thread, cwd: Path):
    from msgflux.nn import Agent  # noqa: PLC0415
    from msgflux.runtime.service import AgentSession  # noqa: PLC0415
    from msgflux.utils.imports import _factory_import_root  # noqa: PLC0415

    parameters = inspect.signature(factory).parameters
    with _factory_import_root(cwd):
        if parameters:
            session = factory(thread)
        else:
            session = factory()
        if inspect.isawaitable(session):
            session = await session
    if isinstance(session, Agent):
        session = AgentSession(session)
    if not isinstance(session, AgentSession):
        raise TypeError("factory must return AgentSession or Agent")
    return session


def _build_factory_service(args: argparse.Namespace, runtime_dir: Path, cwd: Path):
    from msgflux.runtime.service import (  # noqa: PLC0415
        AgentService,
        SQLiteServiceStore,
    )

    agent_id = args.agent_id or "main"
    loaded = _load_factory(args.factory, cwd)
    store = SQLiteServiceStore(runtime_dir / "service.sqlite3")
    try:
        service = AgentService(
            store=store,
            default_agent=agent_id,
        )
    except BaseException:
        store.close()
        raise
    try:
        service.register(
            agent_id,
            lambda thread: _adapt_custom_factory(loaded, thread, cwd),
        )
    except BaseException:
        service.store.close()
        raise
    return service


def _build_manifest_service(args: argparse.Namespace, runtime_dir: Path, cwd: Path):
    from msgflux.runtime.service.local import (  # noqa: PLC0415
        build_manifest_service,
    )

    return build_manifest_service(
        args.config.expanduser().resolve(),
        runtime_dir,
        cwd,
    )


async def _serve(args: argparse.Namespace, *, protocol_out) -> None:
    from msgflux.runtime.service.local.files import prepare_runtime_dir  # noqa: PLC0415

    runtime_dir = prepare_runtime_dir(args.runtime_dir.expanduser())
    cwd = args.cwd.expanduser().resolve()
    if args.config is not None:
        service = _build_manifest_service(args, runtime_dir, cwd)
    else:
        service = _build_factory_service(args, runtime_dir, cwd)
    try:
        from msgflux_acp.protocols.acp.server import serve_stdio  # noqa: PLC0415

        await serve_stdio(
            service,
            agent_id=args.agent_id,
            request_permissions=not args.no_permissions,
            max_text_chunk_bytes=args.max_text_chunk_bytes,
            max_payload_bytes=args.max_payload_bytes,
            max_line_bytes=args.max_line_bytes,
            event_buffer_limit=args.event_buffer_limit,
            output_stream=protocol_out,
        )
    finally:
        try:
            await service.aclose()
        finally:
            service.store.close()


def _prepare_protocol_output(protocol_out):
    fallback = getattr(protocol_out, "buffer", protocol_out)
    try:
        descriptor = os.dup(1)
    except OSError:
        return fallback, None
    stream = os.fdopen(descriptor, "wb")
    try:
        os.dup2(2, 1)
    except OSError:
        stream.close()
        return fallback, None

    def restore() -> None:
        try:
            stream.flush()
        finally:
            try:
                os.dup2(descriptor, 1)
            finally:
                stream.close()

    return stream, restore


def main(argv: list[str] | None = None) -> None:
    """Run the ACP stdio server or print CLI help/version."""
    parser = _parser()
    args = parser.parse_args(argv)
    protocol_out = sys.stdout
    protocol_stream, restore_fd = _prepare_protocol_output(protocol_out)
    # Keep msgflux import-time logging and cprint output away from protocol stdout.
    sys.stdout = sys.stderr
    try:
        asyncio.run(_serve(args, protocol_out=protocol_stream))
    except KeyboardInterrupt:
        pass
    finally:
        if restore_fd is not None:
            restore_fd()
        sys.stdout = protocol_out


__all__ = ["main"]
