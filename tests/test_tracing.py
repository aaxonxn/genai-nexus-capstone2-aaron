"""Unit tests for agent/tracing.py."""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent.tracing import TraceWriter  # noqa: E402


def test_trace_writer_captures_fields_and_redacts_secrets(tmp_path: Path):
    writer = TraceWriter("S01/test session", traces_dir=tmp_path)
    ok = writer.record_turn(
        turn_index=1,
        user_id="e1071",
        user_message="Check ALT-7811",
        assistant_message="Rolled back dep-4471.",
        tool_calls=[
            {
                "name": "get_alert",
                "arguments": {"alert_id": "ALT-7811", "api_key": "secret123"},
                "ok": True,
                "result": {"alert_id": "ALT-7811", "token": "abc"},
                "error": None,
                "duration_ms": 12.4,
            }
        ],
        duration_ms=420.5,
        errors=[],
        model="gemini-2.5-flash",
        stop_reason="completed",
    )
    assert ok is True
    assert writer.path.exists()
    lines = writer.path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["session_id"] == "S01/test session"
    assert row["employee_id"] == "E1071"
    assert row["user_message"] == "Check ALT-7811"
    assert row["assistant_message"] == "Rolled back dep-4471."
    assert row["duration_ms"] == 420.5
    assert row["timestamp"].endswith("Z")
    assert row["tool_calls"][0]["name"] == "get_alert"
    assert row["tool_calls"][0]["arguments"]["api_key"] == "[REDACTED]"
    assert row["tool_calls"][0]["result"]["token"] == "[REDACTED]"
    assert "secret123" not in lines[0]


def test_trace_writer_fails_gracefully_on_unwritable_path(tmp_path: Path):
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("file", encoding="utf-8")
    writer = TraceWriter("S02", traces_dir=blocker)
    assert (
        writer.record_turn(
            turn_index=1,
            user_id="E1088",
            user_message="hi",
            assistant_message="hello",
            tool_calls=[],
            duration_ms=1.0,
        )
        is False
    )
