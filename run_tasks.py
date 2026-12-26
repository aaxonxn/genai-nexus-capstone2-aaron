#!/usr/bin/env python3
"""Official batch task runner invoked by `data/score.py`.

Usage:
    python run_tasks.py <tasks.json> <results.json>

Reads a JSON list of tasks (ignoring any extra fields beyond `id` and `messages`),
runs each task in a fresh conversation session with `agent.core.respond`, and
writes a JSON list of `{"id": ..., "replies": [...]}` preserving message order.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from agent.core import reset_session, respond


def run_tasks(tasks_path: str | Path, results_path: str | Path) -> list[dict]:
    """Execute all tasks in ``tasks_path`` and write replies to ``results_path``."""
    with open(tasks_path, encoding="utf-8") as fh:
        tasks = json.load(fh)

    results: list[dict] = []
    for task in tasks:
        task_id = str(task["id"])
        messages = task.get("messages") or []
        reset_session(task_id)
        replies: list[str] = []
        for msg in messages:
            user_id = str(msg["user"])
            text = str(msg["text"])
            try:
                reply = respond(task_id, user_id, text)
            except Exception as exc:
                reply = f"Error processing message for task {task_id}: {type(exc).__name__}: {exc}"
            replies.append(str(reply or ""))
        results.append({"id": task_id, "replies": replies})

    out_path = Path(results_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
    return results


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print("usage: python run_tasks.py <tasks.json> <results.json>", file=sys.stderr)
        return 2
    run_tasks(args[0], args[1])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
