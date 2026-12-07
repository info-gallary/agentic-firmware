"""One import point for the MCP server class, across SDK generations.

Modules are MCP servers. The same high-level decorator API ships under three
spellings, and which one is importable depends on what the user installed:

  * `fastmcp.FastMCP`                  -- the standalone package
  * `mcp.server.mcpserver.MCPServer`   -- the official SDK, 2.x
  * `mcp.server.fastmcp.FastMCP`       -- the official SDK, 1.x

A module writes `mcp = make_server("thermal-hotspot")` and decorates tools with
`@mcp.tool()`; it never needs to know which one it got.

    ATLASFW_MCP_FLAVOUR=fastmcp|mcpserver|sdk-fastmcp   force one (default: first importable)
"""
from __future__ import annotations

import os

_ERRORS: dict[str, str] = {}


def _try_fastmcp():
    from fastmcp import FastMCP

    return FastMCP, "fastmcp"


def _try_mcpserver():
    from mcp.server.mcpserver import MCPServer

    return MCPServer, "mcpserver"


def _try_sdk_fastmcp():
    from mcp.server.fastmcp import FastMCP

    return FastMCP, "sdk-fastmcp"


_ORDER = {"fastmcp": _try_fastmcp, "mcpserver": _try_mcpserver, "sdk-fastmcp": _try_sdk_fastmcp}


def _resolve():
    want = (os.environ.get("ATLASFW_MCP_FLAVOUR") or "").lower()
    order = list(_ORDER.values())
    if want in _ORDER:
        order.remove(_ORDER[want])
        order.insert(0, _ORDER[want])
    for attempt in order:
        try:
            return attempt()
        except ImportError as exc:  # depends on what is installed
            _ERRORS[attempt.__name__] = str(exc)
    return None, "unavailable"


_ServerClass, SDK_FLAVOUR = _resolve()


def make_server(name: str, instructions: str | None = None):
    """Construct the high-level MCP server object for a module."""
    if _ServerClass is None:
        raise SystemExit(
            "No MCP server implementation is importable; install one with "
            f"`pip install mcp` -- {_ERRORS}"
        )
    try:
        return _ServerClass(name=name, instructions=instructions)
    except TypeError:
        return _ServerClass(name)


def serve_stdio(server) -> None:
    """Run a module over stdio, without FastMCP's start-up banner where it has one.

    The MCP libraries log every request at INFO to stderr, which lands in the
    operator's terminal; modules default to WARNING (ATLASFW_MODULE_LOG_LEVEL).
    """
    import logging

    level = getattr(logging, (os.environ.get("ATLASFW_MODULE_LOG_LEVEL") or "WARNING").upper(),
                    logging.WARNING)
    for name in ("mcp", "fastmcp", "FastMCP"):
        logging.getLogger(name).setLevel(level)
    try:
        server.run(transport="stdio", show_banner=False)
    except TypeError:
        server.run(transport="stdio")


__all__ = ["make_server", "serve_stdio", "SDK_FLAVOUR"]
