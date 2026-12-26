#!/usr/bin/env python3
"""Interactive terminal chat CLI for the Veldra Incident Response Agent.

Usage:
    python chat.py --user <employee ID>
    python chat.py --user E1071 --session my-session
"""
from __future__ import annotations

import argparse
import sys
import uuid

from agent.core import MissingCredentialsError, respond


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Interactive terminal chat with the Veldra Incident Response Agent."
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
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    user_id = args.user.strip().upper()
    session_id = args.session or f"chat-{uuid.uuid4().hex[:8]}"

    print(f"Veldra Incident Response Agent | user={user_id} | session={session_id}")
    print(f"Trace file: traces/{session_id}.jsonl")
    print("Type 'exit' or 'quit' (or Ctrl-D) to end the conversation.\n")

    while True:
        try:
            text = input(f"[{user_id}]> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting chat.")
            return 0
        if not text:
            continue
        if text.lower() in {"exit", "quit"}:
            print("Exiting chat.")
            return 0
        try:
            reply = respond(session_id, user_id, text)
        except MissingCredentialsError as exc:
            print(f"\nConfiguration error: {exc}", file=sys.stderr)
            return 1
        except Exception as exc:
            print(f"\nError: {type(exc).__name__}: {exc}\n", file=sys.stderr)
            continue
        print(f"\n[agent] {reply}\n")


if __name__ == "__main__":
    raise SystemExit(main())
