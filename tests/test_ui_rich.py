"""Unit tests for the Rich terminal UI (`ui/` and `chat.py`).

Uses Rich's `Console(record=True)` / `StringIO` capture to test every component
deterministically without network calls or live Gemini quota usage.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import chat  # noqa: E402
from agent.core import MissingCredentialsError  # noqa: E402
from agent.gemini_key_manager import AllProjectsUnavailableError  # noqa: E402
from ui import (  # noqa: E402
    approval_badge,
    render_action_verification_panel,
    render_agent_panel,
    render_approval_panel,
    render_error_panel,
    render_incident_panel,
    render_incidents_table,
    render_mcp_activity_panel,
    render_status_panel,
    render_turn_result,
    render_user_panel,
    render_welcome_screen,
    severity_badge,
)
from ui.console import capture_renderable  # noqa: E402
from ui.formatter import format_tool_args, redact_display_text  # noqa: E402


def test_welcome_screen_reflects_real_state_and_ascii_fallback():
    uni = capture_renderable(
        render_welcome_screen(
            engineer_id="E1057",
            engineer_name="Kavya Raghunathan",
            model_name="gemini-3.5-flash-lite",
            mcp_verified=True,
            mcp_tool_count=27,
            quota_available=1,
            quota_total=4,
            quota_active_slot="project_2",
            session_id="chat-abc12345",
            trace_path="traces/chat-abc12345.jsonl",
            unicode_supported=True,
        )
    )
    assert "V E L D R A" in uni
    assert "gemini-3.5-flash-lite" in uni
    assert "Verified (27 tools)" in uni
    assert "Kavya Raghunathan (E1057)" in uni
    assert "1/4 cached available" in uni
    assert "Operational" in uni

    unverified = capture_renderable(
        render_welcome_screen(
            engineer_id="E1071",
            model_name="gemini-3.5-flash-lite",
            mcp_verified=False,
            mcp_error="spawn failed",
            credentials_configured=False,
            unicode_supported=False,
        )
    )
    assert "Unverified" in unverified
    assert "Missing API credentials" in unverified
    assert "Operational" not in unverified


def test_severity_and_approval_badges():
    assert severity_badge(1) == ("SEV 1 · CRITICAL", "sev.critical")
    assert severity_badge("Sev 2") == ("SEV 2 · HIGH", "sev.high")
    assert severity_badge(3) == ("SEV 3 · LOW", "sev.low")
    assert severity_badge(None)[1] == "sev.unknown"

    assert approval_badge("pending") == ("PENDING APPROVAL", "approval.pending")
    assert approval_badge("granted") == ("APPROVED", "approval.approved")
    assert approval_badge("rejected") == ("REJECTED", "approval.rejected")
    assert approval_badge("expired") == ("EXPIRED", "approval.expired")
    assert approval_badge("executed") == ("EXECUTED", "approval.executed")
    assert approval_badge("failed") == ("FAILED", "approval.failed")


def test_incident_panel_and_table_formatting():
    single = capture_renderable(
        render_incident_panel(
            {
                "incident_id": "INC-2041",
                "service": "checkout",
                "environment": "production",
                "severity": 1,
                "status": "open",
                "error_rate_5m_pct": 14.2,
                "latency_p95_5m_ms": None,
            }
        )
    )
    assert "INC-2041" in single
    assert "checkout" in single
    assert "SEV 1 · CRITICAL" in single
    assert "14.2%" in single
    assert "p95 Latency" not in single  # missing metrics are never fabricated

    tbl = capture_renderable(
        render_incidents_table(
            [
                {"incident_id": "INC-1001", "service": "payments", "environment": "production", "severity": 1, "status": "open", "title": "Gateway 503"},
                {"incident_id": "INC-1002", "service": "search", "environment": "staging", "severity": 3, "status": "mitigated", "title": "Minor spike"},
            ]
        )
    )
    assert "INC-1001" in tbl and "INC-1002" in tbl
    assert "SEV 1 · CRITICAL" in tbl and "SEV 3 · LOW" in tbl


def test_markdown_agent_and_user_panels():
    user_out = capture_renderable(render_user_panel("E1071", "Investigate checkout."))
    assert "E1071" in user_out
    assert "Investigate checkout." in user_out

    md_reply = "## Root Cause\n\n- Release `dep-4471` caused pool exhaustion.\n\n| Service | Error |\n|---|---|\n| payments | 12% |"
    agent_out = capture_renderable(render_agent_panel(md_reply, model="gemini-3.5-flash-lite", duration_ms=1450.0))
    assert "VELDRA" in agent_out
    assert "Root Cause" in agent_out
    assert "dep-4471" in agent_out
    assert "1.45s" in agent_out


def test_approval_states_never_conflate_approved_with_executed():
    base = {
        "approval_id": "APR-5501",
        "action": "restart",
        "service": "checkout",
        "environment": "production",
        "incident_id": "INC-5501",
        "status": "granted",
        "reason": "Service instability",
    }
    approved_only = capture_renderable(render_approval_panel(base, executed=False))
    assert "APPROVED" in approved_only
    assert "NOT yet been confirmed executed" in approved_only

    executed = capture_renderable(render_approval_panel(base, executed=True))
    assert "EXECUTED" in executed
    assert "confirmed by MCP tool response" in executed

    pending = capture_renderable(render_approval_panel({**base, "status": "pending"}))
    assert "PENDING APPROVAL" in pending

    rejected = capture_renderable(render_approval_panel({**base, "status": "rejected"}))
    assert "REJECTED" in rejected

    expired = capture_renderable(render_approval_panel({**base, "status": "expired"}))
    assert "EXPIRED" in expired

    failed = capture_renderable(render_approval_panel(base, failed=True))
    assert "FAILED" in failed


def test_mcp_activity_success_error_timeout_and_redaction():
    fake_key = "AIza" + "Sy" + "0" * 33
    calls = [
        {"name": "get_alert", "arguments": {"alert_id": "ALT-7811"}, "ok": True, "duration_ms": 12.0},
        {"name": "query_metrics", "arguments": {"service": "checkout", "api_key": fake_key}, "ok": False, "error": f"Request timed out with Bearer secret_tok_999 and {fake_key}", "duration_ms": 30000.0},
        {"name": "restart_service", "arguments": {"service": "checkout"}, "ok": False, "error": "Policy violation: approval required", "duration_ms": 4.0},
    ]
    out = capture_renderable(render_mcp_activity_panel(calls, policy_nudges=["page_sev1_lead:INC-1:E1121"]))
    assert "get_alert" in out
    assert "query_metrics" in out
    assert "restart_service" in out
    assert "1 succeeded, 2 blocked/failed" in out
    assert fake_key not in out
    assert "secret_tok_999" not in out
    assert "[REDACTED]" in out

    assert "secret_value" not in format_tool_args({"key_fingerprint": "abcdef0123456789", "token": "secret_value"})
    assert "AIza" not in redact_display_text(f"leak {fake_key} key_fingerprint=0123456789abcdef")


def test_action_verification_panel_and_turn_composition():
    panel = render_action_verification_panel(
        {
            "succeeded": [
                {"tool": "add_incident_note", "incident_id": "INC-1"},
                {"tool": "page_employee", "employee_id": "E1121", "incident_id": "INC-1"},
            ],
            "pending_approvals": [
                {"tool": "request_approval", "approval_id": "APR-9001", "action": "restart", "service": "checkout"}
            ],
            "failed_or_blocked": [
                {"tool": "restart_service", "error": "Policy violation: approval required", "blocked_by_policy": True}
            ],
        },
        unverified_action_claims=["restart_service:not_executed"],
        unfulfilled_obligations=["page_sev1_lead:INC-1:E1121"],
    )
    assert panel is not None
    txt = capture_renderable(panel)
    assert "Incident note added: INC-1" in txt
    assert "Paged E1121 for INC-1" in txt
    assert "APR-9001" in txt
    assert "Blocked by policy: restart_service" in txt
    assert "Unverified claim caught" in txt
    assert "Unfulfilled obligation" in txt

    items = render_turn_result(
        {
            "reply": "Checked incident.",
            "model": "gemini-3.5-flash-lite",
            "duration_ms": 220.0,
            "stop_reason": "completed",
            "tool_calls": [{"name": "get_incident", "arguments": {"incident_id": "INC-1"}, "ok": True, "duration_ms": 8.0}],
            "structured_cards": {
                "incidents": [{"incident_id": "INC-1", "service": "payments", "environment": "production", "severity": 1, "status": "open"}],
                "approvals": [{"approval_id": "APR-1", "action": "restart", "service": "payments", "environment": "production", "status": "pending"}],
            },
            "action_summary": {
                "succeeded": [],
                "pending_approvals": [{"tool": "request_approval", "approval_id": "APR-1", "action": "restart", "service": "payments"}],
                "failed_or_blocked": [],
            },
        }
    )
    combined = "\n".join(capture_renderable(x) for x in items)
    assert "MCP ACTIVITY" in combined
    assert "INCIDENT DETAILS" in combined
    assert "APPROVAL REQUIRED" in combined
    assert "ACTION VERIFICATION" in combined


def test_error_panels_for_quota_credentials_and_network():
    q = capture_renderable(
        render_error_panel(AllProjectsUnavailableError("All Gemini projects exhausted", earliest_retry_after="2026-12-27T08:00:00Z"))
    )
    assert "QUOTA EXHAUSTED" in q
    assert "reset window" in q

    m = capture_renderable(render_error_panel(MissingCredentialsError("GEMINI_API_KEY not set")))
    assert "CREDENTIALS MISSING" in m

    n = capture_renderable(render_error_panel(ConnectionError("ConnectError: Name or service not known")))
    assert "NETWORK ERROR" in n


def test_chat_cli_commands_empty_input_and_quota_error(monkeypatch: pytest.MonkeyPatch, capsys):
    inputs = iter(["   ", "help", "status", "trigger quota", "exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))

    def fake_respond(_sid: str, _uid: str, msg: str) -> str:
        if msg == "trigger quota":
            raise AllProjectsUnavailableError("Daily quota exhausted")
        return "ok"

    monkeypatch.setattr(chat, "respond", fake_respond)
    rc = chat.main(["--user", "e1057", "--session", "ui-cmd-test", "--ascii"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "COMMANDS" in out
    assert "SYSTEM STATUS" in out
    assert "QUOTA EXHAUSTED" in out
    assert "Session ended" in out


def test_status_panel_never_leaks_fingerprints():
    out = capture_renderable(
        render_status_panel(
            session_id="s1",
            user_id="E1057",
            trace_path="traces/s1.jsonl",
            model_name="gemini-3.5-flash-lite",
            mcp_verified=True,
            mcp_tool_count=27,
            quota_snapshot={
                "configured": True,
                "configured_projects": 2,
                "available_projects": 1,
                "rotation_enabled": True,
                "projects": [
                    {"slot_id": "project_1", "status": "daily_quota_exhausted", "eligible": False, "retry_after": "2026-12-27T07:59:59Z", "retry_after_source": "provider_confirmed"},
                    {"slot_id": "project_2", "status": "active", "eligible": True, "retry_after": None, "retry_after_source": None},
                ],
            },
        )
    )
    assert "1/2 cached available" in out
    assert "project_2" in out
    assert "fingerprint" not in out.lower()
