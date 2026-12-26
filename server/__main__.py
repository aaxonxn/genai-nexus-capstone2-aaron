"""Entry point for running the Veldra MCP server over stdio: `python -m server`."""
from __future__ import annotations

import logging
import sys

from server.mcp_server import create_server


def main() -> None:
    # Ensure all logging goes strictly to stderr so stdout carries only MCP JSON-RPC frames.
    logging.basicConfig(
        level=logging.WARNING,
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    server = create_server()
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
