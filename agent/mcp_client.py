"""MCP stdio client wrapper with dynamic tool discovery and identity protection.

- Never imports ``data/backend.py``.
- Explicitly forwards only required backend env vars (never ``GEMINI_API_KEY``).
- Strips ``requested_by`` from LLM-facing schemas and deterministically injects
  the actual conversation user ID right before calling any mutating MCP tool.
"""
from __future__ import annotations

import asyncio
import copy
import json
import os
import sys
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator

from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TOOL_CALL_TIMEOUT_SECONDS = 30.0

_FORWARDED_ENV_KEYS = (
    "PATH",
    "HOME",
    "PYTHONPATH",
    "VIRTUAL_ENV",
    "VELDRA_DB",
    "VELDRA_AUDIT_LOG",
    "VELDRA_NOW",
    "LANG",
    "LC_ALL",
)


def build_mcp_server_env(source_env: dict[str, str] | None = None) -> dict[str, str]:
    """Construct a minimal subprocess environment for `python -m server`.

    Explicitly forwards VELDRA_DB, VELDRA_AUDIT_LOG, and VELDRA_NOW so evaluator
    overrides survive MCP stdio spawning. Never forwards GEMINI_API_KEY or other
    unrelated secrets.
    """
    src = os.environ if source_env is None else source_env
    env: dict[str, str] = {
        "PYTHONIOENCODING": src.get("PYTHONIOENCODING", "utf-8"),
        "PYTHONDONTWRITEBYTECODE": src.get("PYTHONDONTWRITEBYTECODE", "1"),
    }
    for key in _FORWARDED_ENV_KEYS:
        val = src.get(key)
        if val is not None and val != "":
            env[key] = val
    # Hard defense in depth: ensure no Gemini API key or config can ever slip in.
    for key in list(env.keys()):
        if key.upper().startswith("GEMINI_"):
            env.pop(key, None)
    return env


def strip_requested_by_from_schema(schema: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Remove `requested_by` from a JSON schema object without mutating the original.

    Returns ``(sanitized_schema, requires_requested_by_injection)``.
    """
    sanitized = copy.deepcopy(schema) if schema else {"type": "object", "properties": {}}
    props = sanitized.get("properties")
    had_field = False
    if isinstance(props, dict) and "requested_by" in props:
        had_field = True
        props.pop("requested_by", None)
    req = sanitized.get("required")
    if isinstance(req, list) and "requested_by" in req:
        had_field = True
        sanitized["required"] = [item for item in req if item != "requested_by"]
    return sanitized, had_field


@dataclass(frozen=True)
class DiscoveredTool:
    """An MCP tool discovered dynamically with its LLM-safe input schema."""

    name: str
    description: str
    llm_input_schema: dict[str, Any]
    inject_requested_by: bool


@dataclass(frozen=True)
class ToolCallOutcome:
    """Structured result of invoking a single MCP tool."""

    name: str
    arguments: dict[str, Any]
    ok: bool
    result: Any
    error: str | None
    duration_ms: float


def _resolve_tool_timeout(override: float | None) -> float:
    if override is not None:
        return max(0.01, float(override))
    raw = os.environ.get("MCP_TOOL_TIMEOUT_SECONDS")
    if raw:
        try:
            val = float(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return DEFAULT_TOOL_CALL_TIMEOUT_SECONDS


class VeldraMCPClient:
    """Session-scoped async wrapper around an official MCP Python SDK ClientSession."""

    def __init__(
        self,
        session: ClientSession,
        *,
        tool_timeout_seconds: float | None = None,
    ) -> None:
        self._session = session
        self._tools: dict[str, DiscoveredTool] = {}
        self._tool_timeout_seconds = _resolve_tool_timeout(tool_timeout_seconds)

    async def discover_tools(self) -> list[DiscoveredTool]:
        """Query the MCP server for tools and build LLM-safe schemas."""
        resp = await self._session.list_tools()
        discovered: list[DiscoveredTool] = []
        self._tools.clear()
        for tool in resp.tools:
            raw_schema = dict(tool.inputSchema) if tool.inputSchema else {"type": "object", "properties": {}}
            llm_schema, needs_user = strip_requested_by_from_schema(raw_schema)
            item = DiscoveredTool(
                name=tool.name,
                description=tool.description or "",
                llm_input_schema=llm_schema,
                inject_requested_by=needs_user,
            )
            self._tools[tool.name] = item
            discovered.append(item)
        return discovered

    @property
    def tools(self) -> list[DiscoveredTool]:
        return list(self._tools.values())

    async def read_resource(self, uri: str) -> str:
        """Read an MCP resource URI as text."""
        res = await self._session.read_resource(uri)
        return "\n".join(getattr(c, "text", str(c)) for c in res.contents)

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None,
        *,
        user_id: str,
        timeout_seconds: float | None = None,
    ) -> ToolCallOutcome:
        """Invoke a discovered MCP tool, injecting verified `requested_by` if needed.

        Any `requested_by` value produced by the LLM is unconditionally discarded
        and overwritten with ``user_id``.
        """
        started = time.perf_counter()
        safe_args = copy.deepcopy(dict(arguments or {}))
        # Always drop LLM-supplied requested_by to prevent spoofing.
        safe_args.pop("requested_by", None)

        spec = self._tools.get(name)
        if spec is None:
            duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
            return ToolCallOutcome(
                name=name,
                arguments=safe_args,
                ok=False,
                result=None,
                error=f"Unknown tool {name!r}. Available tools: {', '.join(sorted(self._tools))}.",
                duration_ms=duration_ms,
            )

        if spec.inject_requested_by:
            safe_args["requested_by"] = str(user_id).strip().upper()

        eff_timeout = (
            max(0.01, float(timeout_seconds))
            if timeout_seconds is not None
            else self._tool_timeout_seconds
        )
        try:
            call_result = await asyncio.wait_for(
                self._session.call_tool(name, safe_args),
                timeout=eff_timeout,
            )
        except (asyncio.TimeoutError, TimeoutError):
            duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
            # Never auto-retry: a mutating MCP tool may have completed on the server
            # even though the client timed out waiting for the response.
            return ToolCallOutcome(
                name=name,
                arguments=safe_args,
                ok=False,
                result=None,
                error=(
                    f"TimeoutError: MCP tool {name!r} timed out after {eff_timeout:.2f}s. "
                    "The server may still have completed the operation; inspect live state "
                    "before retrying any mutating action."
                ),
                duration_ms=duration_ms,
            )
        except Exception as exc:
            duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
            return ToolCallOutcome(
                name=name,
                arguments=safe_args,
                ok=False,
                result=None,
                error=f"{type(exc).__name__}: {exc}",
                duration_ms=duration_ms,
            )

        duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
        if getattr(call_result, "isError", False):
            err_text = "\n".join(getattr(c, "text", str(c)) for c in call_result.content)
            return ToolCallOutcome(
                name=name,
                arguments=safe_args,
                ok=False,
                result=None,
                error=err_text,
                duration_ms=duration_ms,
            )

        if getattr(call_result, "structuredContent", None) is not None:
            payload: Any = call_result.structuredContent
        elif call_result.content:
            raw_text = "\n".join(getattr(c, "text", str(c)) for c in call_result.content)
            try:
                payload = json.loads(raw_text)
            except (json.JSONDecodeError, TypeError):
                payload = raw_text
        else:
            payload = None

        return ToolCallOutcome(
            name=name,
            arguments=safe_args,
            ok=True,
            result=payload,
            error=None,
            duration_ms=duration_ms,
        )


@asynccontextmanager
async def open_mcp_client(
    *,
    source_env: dict[str, str] | None = None,
    cwd: Path | None = None,
) -> AsyncIterator[VeldraMCPClient]:
    """Spawn `python -m server` over stdio and yield an initialized VeldraMCPClient."""
    env = build_mcp_server_env(source_env)
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "server"],
        env=env,
        cwd=str(cwd or REPO_ROOT),
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            client = VeldraMCPClient(session)
            await client.discover_tools()
            yield client
