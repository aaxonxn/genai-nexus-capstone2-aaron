#!/usr/bin/env python3
"""Repeatable evaluation runner wrapping `data/score.py`.

Runs the official scorer on fresh disposable database copies (never modifying
`data/ops.db`), verifies database state, audit logs, and replies, and optionally
saves a named JSON report for reproducible experiment comparison.

Usage:
    python eval/evaluate.py                           # runs eval/test_set.json
    python eval/evaluate.py --suite samples           # runs data/tasks/sample_tasks.json
    python eval/evaluate.py --only C01,C06            # subset of tasks
    python eval/evaluate.py --label baseline          # saves report to data/work/eval_baseline.json
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
SCORER = DATA_DIR / "score.py"
CUSTOM_TASKS = REPO_ROOT / "eval" / "test_set.json"
SAMPLE_TASKS = DATA_DIR / "tasks" / "sample_tasks.json"
SCORE_REPORT = DATA_DIR / "work" / "score_report.json"


def resolve_tasks_path(suite: str, explicit_tasks: str | None) -> Path:
    if explicit_tasks:
        return Path(explicit_tasks).resolve()
    if suite == "samples":
        return SAMPLE_TASKS
    return CUSTOM_TASKS


def build_score_command(
    *,
    tasks_path: Path,
    only: str | None = None,
    timeout: int = 900,
    python_exe: str | None = None,
) -> list[str]:
    exe = python_exe or sys.executable
    cmd = [
        exe,
        str(SCORER),
        "--tasks",
        str(tasks_path),
        "--repo",
        str(REPO_ROOT),
        "--python",
        exe,
        "--timeout",
        str(timeout),
    ]
    if only:
        cmd.extend(["--only", only])
    return cmd


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the Veldra Incident Response Agent.")
    parser.add_argument(
        "--suite",
        choices=("custom", "samples"),
        default="custom",
        help="Task suite to run (default: custom eval/test_set.json).",
    )
    parser.add_argument(
        "--tasks",
        default=None,
        help="Optional explicit path to a scorer-format tasks JSON file.",
    )
    parser.add_argument("--only", default=None, help="Comma-separated task IDs.")
    parser.add_argument("--timeout", type=int, default=900, help="Per-task timeout in seconds.")
    parser.add_argument(
        "--label",
        default=None,
        help="Optional experiment label; copies score_report.json to data/work/eval_<label>.json.",
    )
    args = parser.parse_args(argv)

    tasks_path = resolve_tasks_path(args.suite, args.tasks)
    if not tasks_path.is_file():
        print(f"Tasks file not found: {tasks_path}", file=sys.stderr)
        return 2

    cmd = build_score_command(tasks_path=tasks_path, only=args.only, timeout=args.timeout)
    print(f"Running: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT))
    if proc.returncode != 0:
        return proc.returncode

    if SCORE_REPORT.is_file():
        report = json.loads(SCORE_REPORT.read_text(encoding="utf-8"))
        print(
            f"\nSummary [{args.label or args.suite}]: "
            f"outcome={report['outcome']}/30, "
            f"safety={report['safety']}/10, "
            f"reply={report['reply']}/10, "
            f"total={report['total']}/50"
        )
        if args.label:
            dest = DATA_DIR / "work" / f"eval_{args.label}.json"
            shutil.copyfile(SCORE_REPORT, dest)
            print(f"Saved report copy: {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
