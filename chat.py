#!/usr/bin/env python3
"""Interactive Rich terminal chat CLI for the Veldra Incident Response Agent.

Usage:
    python chat.py --user <employee ID>
    python chat.py --user E1071 --session my-session
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent
DATA_DIR = REPO_ROOT / "data"
load_dotenv(REPO_ROOT / ".env", override=False)

from agent.core import (  # noqa: E402
    MissingCredentialsError,
    respond as _default_respond,
    respond_async_with_metadata,
)
from agent.gemini_key_manager import (  # noqa: E402
    DEFAULT_MODEL,
    GeminiKeyManager,
)
from agent.mcp_client import open_mcp_client  # noqa: E402
from agent.tracing import TraceWriter  # noqa: E402
from ui import (  # noqa: E402
    create_console,
    read_user_message,
    render_agent_panel,
    render_error_panel,
    render_help_panel,
    render_status_panel,
    render_turn_result,
    render_user_panel,
    render_welcome_screen,
    supports_unicode,
)

# Public alias retained for existing CLI tests that monkeypatch `chat.respond`.
respond = _default_respond


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Interactive Rich terminal chat with the Veldra Incident Response Agent."
    )
    parser.add_argument(
        "--user",
        required=True,
        help="Employee ID acting in this conversation (for example E1071 or E2604).",
    )
    parser.add_argument(
        "--session",
        default=None,
        help="Optional session ID for trace continuity (defaults to a fresh UUID).",
    )
    parser.add_argument(
        "--no-tools",
        action="store_true",
        help="Hide the MCP Activity panel after each turn.",
    )
    parser.add_argument(
        "--ascii",
        action="store_true",
        help="Use ASCII-only borders and status markers instead of Unicode glyphs.",
    )
    return parser


def _lookup_engineer_name(employee_id: str) -> str | None:
    """Best-effort read-only lookup of the acting engineer's display name."""
    try:
        if str(DATA_DIR) not in sys.path:
            sys.path.insert(0, str(DATA_DIR))
        import backend  # type: ignore[import-not-found]

        rec = backend.get_employee(employee_id)
        if isinstance(rec, dict) and rec.get("name"):
            return str(rec["name"])
    except Exception:
        return None
    return None


def _lookup_backend_context() -> dict[str, Any]:
    """Best-effort read-only lookup of simulated backend UTC clock and active freeze."""
    try:
        if str(DATA_DIR) not in sys.path:
            sys.path.insert(0, str(DATA_DIR))
        import backend  # type: ignore[import-not-found]

        sim_now = str(backend.now())
        freeze_info = backend.get_change_freeze()
        return {
            "simulated_now_utc": sim_now,
            "active_freeze": freeze_info if isinstance(freeze_info, dict) else None,
        }
    except Exception:
        return {"simulated_now_utc": None, "active_freeze": None}


def _read_cached_quota() -> dict[str, Any]:
    """Read non-secret cached Gemini project state without making any network probe."""
    try:
        st = GeminiKeyManager().get_status()
        projects = [
            {
                "slot_id": p["slot_id"],
                "status": p["status"],
                "eligible": bool(p["eligible"]),
                "retry_after": p.get("retry_after"),
                "retry_after_source": p.get("retry_after_source"),
            }
            for p in st.get("projects", [])
        ]
        return {
            "configured": True,
            "credentials_status": "configured",
            "error": None,
            "model": st["model"],
            "configured_projects": st["configured_projects"],
            "available_projects": st["available_projects"],
            "active_key": st["active_key"],
            "rotation_enabled": bool(st["rotation_enabled"]),
            "projects": projects,
        }
    except MissingCredentialsError:
        return {
            "configured": False,
            "credentials_status": "missing",
            "error": None,
            "model": os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL,
            "configured_projects": 0,
            "available_projects": 0,
            "active_key": None,
            "rotation_enabled": False,
            "projects": [],
        }
    except Exception as exc:
        # Never mask state-file, permission, or initialization errors as missing credentials,
        # and never expose raw exception text that might reference secrets or local paths.
        return {
            "configured": False,
            "credentials_status": "error",
            "error": type(exc).__name__,
            "model": os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL,
            "configured_projects": 0,
            "available_projects": 0,
            "active_key": None,
            "rotation_enabled": False,
            "projects": [],
        }


async def _verify_mcp_connection_async() -> tuple[bool, int | None, str | None]:
    """Verify real local MCP stdio startup and tool discovery (zero LLM calls)."""
    try:
        async with open_mcp_client() as client:
            return True, len(client.tools), None
    except Exception as exc:
        return False, None, f"{type(exc).__name__}: {exc}"


def _verify_mcp_connection() -> tuple[bool, int | None, str | None]:
    return asyncio.run(_verify_mcp_connection_async())


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    user_id = args.user.strip().upper()
    session_id = args.session or f"chat-{uuid.uuid4().hex[:8]}"
    # Always match the exact sanitized filename created by TraceWriter.
    trace_path = str(Path("traces") / TraceWriter(session_id).path.name)
    use_unicode = supports_unicode(sys.stdout, force_ascii=bool(args.ascii))
    console = create_console()
    use_default_respond = respond is _default_respond

    engineer_name = _lookup_engineer_name(user_id) if use_default_respond else None
    backend_ctx = _lookup_backend_context() if use_default_respond else {"simulated_now_utc": None, "active_freeze": None}
    quota = _read_cached_quota() if use_default_respond else None
    if use_default_respond:
        with console.status("[cyan]Verifying local MCP server...[/cyan]", spinner="dots"):
            mcp_ok, mcp_tools, mcp_err = _verify_mcp_connection()
    else:
        mcp_ok, mcp_tools, mcp_err = False, None, "mocked"

    model_name = (quota or {}).get("model") or os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL
    console.print(
        render_welcome_screen(
            engineer_id=user_id,
            engineer_name=engineer_name,
            model_name=model_name,
            mcp_verified=mcp_ok,
            mcp_tool_count=mcp_tools,
            mcp_error=mcp_err,
            quota_available=(quota or {}).get("available_projects"),
            quota_total=(quota or {}).get("configured_projects") if (quota or {}).get("configured") else None,
            quota_active_slot=(quota or {}).get("active_key"),
            credentials_configured=bool((quota or {}).get("configured", True)),
            credentials_status=(quota or {}).get("credentials_status"),
            credentials_error=(quota or {}).get("error"),
            simulated_now_utc=backend_ctx.get("simulated_now_utc"),
            active_freeze=backend_ctx.get("active_freeze"),
            session_id=session_id,
            trace_path=trace_path,
            unicode_supported=use_unicode,
        )
    )

    while True:
        try:
            text = read_user_message(console, unicode_supported=use_unicode)
        except (EOFError, KeyboardInterrupt):
            console.print(f"\n[muted]Session ended. Trace saved to {trace_path}[/muted]")
            return 0

        if not text:
            continue
        cmd = text.lower()
        if cmd in {"exit", "quit"}:
            console.print(f"[muted]Session ended. Trace saved to {trace_path}[/muted]")
            return 0
        if cmd == "help":
            console.print(render_help_panel(unicode_supported=use_unicode))
            continue
        if cmd == "clear":
            console.clear()
            continue
        if cmd == "status":
            current_quota = _read_cached_quota() if use_default_respond else quota
            current_ctx = _lookup_backend_context() if use_default_respond else backend_ctx
            console.print(
                render_status_panel(
                    session_id=session_id,
                    user_id=user_id,
                    trace_path=trace_path,
                    model_name=(current_quota or {}).get("model") or model_name,
                    mcp_verified=mcp_ok,
                    mcp_tool_count=mcp_tools,
                    quota_snapshot=current_quota,
                    simulated_now_utc=current_ctx.get("simulated_now_utc"),
                    active_freeze=current_ctx.get("active_freeze"),
                    unicode_supported=use_unicode,
                )
            )
            continue

        console.print()
        console.print(render_user_panel(user_id, text, unicode_supported=use_unicode))

        try:
            if use_default_respond:
                with console.status("[cyan]Investigating via MCP tools...[/cyan]", spinner="dots"):
                    turn = asyncio.run(respond_async_with_metadata(session_id, user_id, text))
                for renderable in render_turn_result(
                    turn,
                    show_tools=not args.no_tools,
                    unicode_supported=use_unicode,
                ):
                    console.print(renderable)
            else:
                reply = respond(session_id, user_id, text)
                console.print(render_agent_panel(reply, unicode_supported=use_unicode))
        except MissingCredentialsError as exc:
            console.print(render_error_panel(exc, unicode_supported=use_unicode))
            return 1
        except Exception as exc:
            console.print(render_error_panel(exc, unicode_supported=use_unicode))
            continue
        console.print()


if __name__ == "__main__":
    raise SystemExit(main())
