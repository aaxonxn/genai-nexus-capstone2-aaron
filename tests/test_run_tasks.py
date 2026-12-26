"""Unit tests for run_tasks.py contract and error isolation."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import run_tasks  # noqa: E402


def test_run_tasks_ignores_extra_fields_and_preserves_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    tasks_file = tmp_path / "tasks.json"
    results_file = tmp_path / "out" / "results.json"
    tasks_file.write_text(
        json.dumps(
            [
                {
                    "id": "T01",
                    "title": "Extra field ignored",
                    "expected": "Extra field ignored",
                    "messages": [
                        {"user": "E1071", "text": "msg 1"},
                        {"user": "E1071", "text": "msg 2"},
                    ],
                },
                {
                    "id": "T02",
                    "messages": [{"user": "E1088", "text": "boom"}],
                },
            ]
        ),
        encoding="utf-8",
    )

    reset_calls: list[str] = []

    def _fake_respond(session_id: str, user: str, text: str) -> str:
        if text == "boom":
            raise RuntimeError("simulated error")
        return f"{session_id}:{user}:{text}"

    monkeypatch.setattr(run_tasks, "reset_session", lambda sid: reset_calls.append(sid))
    monkeypatch.setattr(run_tasks, "respond", _fake_respond)

    rc = run_tasks.main([str(tasks_file), str(results_file)])
    assert rc == 0
    assert reset_calls == ["T01", "T02"]

    data = json.loads(results_file.read_text(encoding="utf-8"))
    assert len(data) == 2
    assert data[0] == {
        "id": "T01",
        "replies": ["T01:E1071:msg 1", "T01:E1071:msg 2"],
    }
    assert data[1]["id"] == "T02"
    assert len(data[1]["replies"]) == 1
    assert "RuntimeError: simulated error" in data[1]["replies"][0]
