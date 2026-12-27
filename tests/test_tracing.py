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


def test_trace_writer_redacts_secret_values_in_free_text_and_logs_nudge_flag(tmp_path: Path):
    s_aiza = "AIzaSyFakeSecretValue_1234567890abcdef"
    s_aq = "AQ.FakeSecretValue_0987654321fedcba"
    s_bearer = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.fake.sig"
    writer = TraceWriter("redact-test", traces_dir=tmp_path)
    ok = writer.record_turn(
        turn_index=1,
        user_id="E1042",
        user_message=f"Check ALT-7811 using key {s_aiza} and Bearer {s_bearer}",
        assistant_message=f"Investigated dep-4471 (note: {s_aq}). No secret leaked.",
        tool_calls=[
            {
                "name": "search_logs",
                "arguments": {"query": "https://example.invalid/?api_key=querySecret99"},
                "ok": False,
                "result": {"entries": [{"message": f"bad env GEMINI_API_KEY_2={s_aq} on INC-3403"}]},
                "error": f"Auth failed with Bearer {s_bearer}",
                "duration_ms": 5.0,
            }
        ],
        duration_ms=10.0,
        errors=[f"ClientError key={s_aiza}"],
        model="gemini-3.5-flash-lite",
        stop_reason="completed",
        policy_nudge_sent=True,
        policy_nudges=["verify_sev1:INC-3403", f"page_sev1_lead:INC-3403:{s_aiza}"],
        unfulfilled_obligations=[f"page_sev1_lead:INC-3403:{s_aq}"],
        unverified_action_claims=[f"update_incident_mitigated:not_executed:Bearer {s_bearer}"],
        action_summary={"succeeded": [], "pending_approvals": [], "failed_or_blocked": [{"tool": "update_incident", "error": s_aiza, "blocked_by_policy": True}]},
    )
    assert ok is True
    raw = writer.path.read_text(encoding="utf-8")
    for secret in (s_aiza, s_aq, s_bearer, "querySecret99"):
        assert secret not in raw
    row = json.loads(raw.splitlines()[0])
    assert row["policy_nudge_sent"] is True
    assert row["policy_nudges"] == ["verify_sev1:INC-3403", "page_sev1_lead:INC-3403:[REDACTED]"]
    assert row["unfulfilled_obligations"] == ["page_sev1_lead:INC-3403:[REDACTED]"]
    assert row["unverified_action_claims"] == ["update_incident_mitigated:not_executed:Bearer [REDACTED]"]
    assert row["action_summary"]["failed_or_blocked"][0]["error"] == "[REDACTED]"
    # Ordinary operational IDs are preserved untouched.
    assert "ALT-7811" in row["user_message"]
    assert "dep-4471" in row["assistant_message"]
    assert "INC-3403" in row["tool_calls"][0]["result"]["entries"][0]["message"]
