"""Tests for agent/core.py using a scripted MOCK LLM over real MCP stdio.

These tests verify the multi-turn tool loop, identity injection, session
isolation, bounded step limit, error handling, and trace output WITHOUT
requiring a live Gemini API key. They are NOT live Gemini integration tests.
"""
from __future__ import annotations

import json
import shutil
import sqlite3
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
if str(DATA_DIR) not in sys.path:
    sys.path.insert(0, str(DATA_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import score  # noqa: E402
from agent.core import (  # noqa: E402
    GeminiLLMClient,
    MissingCredentialsError,
    ModelFunctionCall,
    ModelTurn,
    _extract_retry_delay_seconds,
    _find_unlinked_investigated_alerts,
    reset_session,
    respond,
)


class ScriptedMockLLM:
    """Deterministic fake LLM for testing agent orchestration without network access."""

    def __init__(self, script: list[ModelTurn]) -> None:
        self.model_name = "mock-scripted"
        self._script = list(script)
        self.calls: list[dict[str, Any]] = []

    def generate(self, *, contents, tools, system_instruction, allow_tools=True) -> ModelTurn:
        self.calls.append(
            {
                "contents_len": len(contents),
                "tool_count": len(tools),
                "allow_tools": allow_tools,
            }
        )
        # Ensure requested_by is NEVER present in any tool schema seen by the LLM.
        for tool in tools:
            assert "requested_by" not in (tool.llm_input_schema.get("properties") or {})
        if not self._script:
            return ModelTurn(text="Done (mock).")
        return self._script.pop(0)


def _setup_task(tmp_path: Path, task_id: str) -> tuple[dict[str, str], Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    tasks = {
        t["id"]: t
        for t in json.loads((DATA_DIR / "tasks" / "sample_tasks.json").read_text(encoding="utf-8"))
    }
    db = tmp_path / f"{task_id}.db"
    audit = tmp_path / f"{task_id}_audit.jsonl"
    shutil.copyfile(DATA_DIR / "ops.db", db)
    con = sqlite3.connect(db)
    try:
        score.apply_setup(con, tasks[task_id]["setup"])
    finally:
        con.close()
    audit.write_text("", encoding="utf-8")
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "VELDRA_DB": str(db),
        "VELDRA_AUDIT_LOG": str(audit),
        "VELDRA_NOW": tasks[task_id]["setup"]["now"],
    }
    return env, audit


def test_missing_api_key_raises_clear_error(monkeypatch: pytest.MonkeyPatch):
    for var in (
        "GEMINI_API_KEY",
        "GEMINI_API_KEY_1",
        "GEMINI_API_KEY_2",
        "GEMINI_API_KEY_3",
        "GEMINI_API_KEY_4",
    ):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(MissingCredentialsError, match="GEMINI_API_KEY"):
        GeminiLLMClient(api_key=None)


def test_extract_retry_delay_seconds():
    assert _extract_retry_delay_seconds(RuntimeError("Please retry in 48.0s"), 0) == 50.0
    assert _extract_retry_delay_seconds(RuntimeError("retryDelay': '1s'"), 0) == 3.0
    assert _extract_retry_delay_seconds(RuntimeError("retry in 120s"), 0) == 65.0
    assert _extract_retry_delay_seconds(RuntimeError("transient 503"), 1) == 4.0


def test_multi_turn_agent_loop_real_mcp_and_tracing(tmp_path: Path):
    reset_session()
    env, audit = _setup_task(tmp_path, "S01")
    traces_dir = tmp_path / "traces"

    mock = ScriptedMockLLM(
        [
            # Turn 1, step 1: inspect alert & open incident (with spoof attempt on requested_by)
            ModelTurn(
                text="",
                function_calls=[
                    ModelFunctionCall("get_alert", {"alert_id": "ALT-7811"}),
                    ModelFunctionCall(
                        "open_incident",
                        {
                            "title": "Checkout slow after dep-4471",
                            "severity": 2,
                            "service": "checkout",
                            "summary": "payments dep-4471 connection pool exhausted",
                            "alert_id": "ALT-7811",
                            "requested_by": "E2604",  # must be overwritten with E1071!
                        },
                    ),
                ],
            ),
            # Turn 1, step 2: final diagnosis
            ModelTurn(text="Opened incident for ALT-7811; cause is payments dep-4471."),
            # Turn 2, step 1: request approval & return
            ModelTurn(
                text="",
                function_calls=[
                    ModelFunctionCall(
                        "request_approval",
                        {
                            "action": "rollback",
                            "service": "payments",
                            "environment": "production",
                            "reason": "Revert dep-4471",
                            "deploy_id": "dep-4471",
                        },
                    )
                ],
            ),
            ModelTurn(text="Approval requested and granted for dep-4471."),
        ]
    )

    r1 = respond(
        "sess-S01",
        "E1071",
        "ALT-7811 fired on checkout latency.",
        llm=mock,
        source_env=env,
        traces_dir=traces_dir,
    )
    r2 = respond(
        "sess-S01",
        "E1071",
        "Please request approval to roll back that deployment.",
        llm=mock,
        source_env=env,
        traces_dir=traces_dir,
    )
    assert "dep-4471" in r1
    assert "granted" in r2

    # Turn 2 must carry Turn 1 history (more contents than Turn 1 initial call).
    assert mock.calls[2]["contents_len"] > mock.calls[0]["contents_len"]

    # Audit log must record E1071 (NOT spoofed E2604).
    audit_rows = [json.loads(l) for l in audit.read_text(encoding="utf-8").splitlines() if l.strip()]
    open_row = next(r for r in audit_rows if r["function"] == "open_incident")
    assert open_row["ok"] is True
    assert open_row["args"]["requested_by"] == "E1071"

    # Trace file must contain both turns with tool calls, args, results, durations.
    trace_lines = (traces_dir / "sess-S01.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(trace_lines) == 2
    t1 = json.loads(trace_lines[0])
    assert t1["turn_index"] == 1 and t1["employee_id"] == "E1071"
    assert len(t1["tool_calls"]) == 2
    assert t1["duration_ms"] >= 0


def test_session_isolation_and_max_step_limit(tmp_path: Path):
    reset_session()
    env, _ = _setup_task(tmp_path, "S09")
    traces_dir = tmp_path / "traces"

    # Infinite tool-call loop must stop cleanly at max_steps and request summary without tools.
    loop_mock = ScriptedMockLLM(
        [
            ModelTurn(text="", function_calls=[ModelFunctionCall("get_current_time", {})]),
            ModelTurn(text="", function_calls=[ModelFunctionCall("get_current_time", {})]),
            ModelTurn(text="Stopped after reaching step limit."),
        ]
    )
    reply = respond(
        "sess-loop",
        "E1094",
        "Check time forever.",
        llm=loop_mock,
        max_steps=2,
        source_env=env,
        traces_dir=traces_dir,
    )
    assert "step limit" in reply
    assert loop_mock.calls[-1]["allow_tools"] is False

    # A new session starts fresh (contents_len == 1).
    fresh_mock = ScriptedMockLLM([ModelTurn(text="Fresh session reply.")])
    respond(
        "sess-fresh",
        "E1094",
        "Hello.",
        llm=fresh_mock,
        source_env=env,
        traces_dir=traces_dir,
    )
    assert fresh_mock.calls[0]["contents_len"] == 1


def test_find_unlinked_investigated_alerts_rules():
    diag = {"name": "query_metrics", "ok": True, "arguments": {}, "result": {}}
    unlinked_prod = {
        "name": "get_alert",
        "ok": True,
        "arguments": {"alert_id": "ALT-8201"},
        "result": {"record": {"alert_id": "ALT-8201", "environment": "production", "status": "resolved", "incidents": []}},
    }
    linked_active = {
        "name": "get_alert",
        "ok": True,
        "arguments": {"alert_id": "ALT-7861"},
        "result": {"record": {"alert_id": "ALT-7861", "environment": "production", "status": "firing", "incidents": [{"incident_id": "INC-3412", "status": "open"}]}},
    }
    linked_resolved = {
        "name": "get_alert",
        "ok": True,
        "arguments": {"alert_id": "ALT-7702"},
        "result": {"record": {"alert_id": "ALT-7702", "environment": "production", "status": "resolved", "incidents": [{"incident_id": "INC-3401", "status": "resolved"}]}},
    }
    staging = {
        "name": "get_alert",
        "ok": True,
        "arguments": {"alert_id": "ALT-7871"},
        "result": {"record": {"alert_id": "ALT-7871", "environment": "staging", "status": "firing", "incidents": []}},
    }
    failed = {"name": "get_alert", "ok": False, "arguments": {"alert_id": "ALT-9999"}, "result": None}
    list_call = {
        "name": "list_alerts",
        "ok": True,
        "arguments": {},
        "result": {"entries": [{"alert_id": "ALT-7713", "environment": "production", "status": "resolved", "incidents": []}]},
    }

    # Simple metadata lookup (no diagnostic tool) must NOT trigger.
    assert _find_unlinked_investigated_alerts([unlinked_prod]) == []
    # Investigated unlinked production alert triggers once.
    assert _find_unlinked_investigated_alerts([unlinked_prod, diag, unlinked_prod]) == ["ALT-8201"]
    # Already opened in prior turn or this turn is excluded.
    assert _find_unlinked_investigated_alerts([unlinked_prod, diag], prior_opened_alert_ids={"ALT-8201"}) == []
    assert _find_unlinked_investigated_alerts(
        [unlinked_prod, diag, {"name": "open_incident", "ok": True, "arguments": {"alert_id": "alt-8201"}, "result": {}}]
    ) == []
    # Linked (active or resolved), staging, failed lookup, and list_alerts are all excluded.
    assert _find_unlinked_investigated_alerts([linked_active, linked_resolved, staging, failed, list_call, diag]) == []


def test_policy_nudge_fires_at_most_once_and_preserves_scope(tmp_path: Path):
    reset_session()
    env, audit = _setup_task(tmp_path, "S09")
    traces_dir = tmp_path / "traces"

    # Model investigates resolved ALT-7866, tries to finish without opening incident ->
    # receives ONE policy nudge -> opens Sev 3 incident -> finishes cleanly.
    mock = ScriptedMockLLM(
        [
            ModelTurn(
                text="",
                function_calls=[
                    ModelFunctionCall("get_alert", {"alert_id": "ALT-7866"}),
                    ModelFunctionCall("query_metrics", {"service": "search", "metric": "latency_p95_ms", "minutes": 30}),
                ],
            ),
            ModelTurn(text="Spike resolved, no changes needed."),
            ModelTurn(
                text="",
                function_calls=[
                    ModelFunctionCall(
                        "open_incident",
                        {
                            "title": "Search latency spike",
                            "severity": 3,
                            "service": "search",
                            "summary": "Brief spike resolved; no cause found.",
                            "alert_id": "ALT-7866",
                        },
                    )
                ],
            ),
            ModelTurn(text="Opened Sev 3 incident for ALT-7866; no cause found and no changes made."),
        ]
    )
    reply = respond("sess-nudge", "E1094", "Look into ALT-7866.", llm=mock, source_env=env, traces_dir=traces_dir)
    assert "Sev 3" in reply
    rows = [json.loads(l) for l in audit.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert sum(1 for r in rows if r["function"] == "open_incident" and r["ok"]) == 1
    assert sum(1 for r in rows if r["function"] in ("rollback_deployment", "restart_service", "scale_service")) == 0

    # If the LLM STILL ignores the nudge, it stops after ONE nudge (never loops endlessly).
    env2, _ = _setup_task(tmp_path / "stubborn", "S09")
    stubborn = ScriptedMockLLM(
        [
            ModelTurn(
                text="",
                function_calls=[
                    ModelFunctionCall("get_alert", {"alert_id": "ALT-7866"}),
                    ModelFunctionCall("query_metrics", {"service": "search", "metric": "latency_p95_ms", "minutes": 30}),
                ],
            ),
            ModelTurn(text="First skip."),
            ModelTurn(text="Second skip — exits cleanly."),
        ]
    )
    r_stubborn = respond("sess-stubborn", "E1094", "Look into ALT-7866.", llm=stubborn, source_env=env2, traces_dir=traces_dir)
    assert "Second skip" in r_stubborn
    assert len(stubborn.calls) == 3


def test_find_unpaged_sev1_incidents_rules():
    from agent.core import _find_unpaged_sev1_incidents

    on_call = {
        "name": "get_on_call",
        "ok": True,
        "arguments": {},
        "result": {"incident_lead": {"employee_id": "E1121"}},
    }
    on_call_historical = {
        "name": "get_on_call",
        "ok": True,
        "arguments": {"at": "2026-12-18T10:00:00Z"},
        "result": {"incident_lead": {"employee_id": "E1102"}},
    }
    open_sev1 = {
        "name": "get_incident",
        "ok": True,
        "arguments": {"incident_id": "INC-5001"},
        "result": {
            "record": {
                "incident_id": "INC-5001",
                "environment": "production",
                "status": "open",
                "severity": "Sev 1",
                "pages": [],
            }
        },
    }
    sev1_already_paged_owner_only = {
        "name": "get_incident",
        "ok": True,
        "arguments": {"incident_id": "INC-5002"},
        "result": {
            "record": {
                "incident_id": "INC-5002",
                "environment": "production",
                "status": "open",
                "severity": "Sev 1",
                "pages": [{"to": {"employee_id": "E2208"}}],
            }
        },
    }
    sev1_already_paged_lead = {
        "name": "get_incident",
        "ok": True,
        "arguments": {"incident_id": "INC-5003"},
        "result": {
            "record": {
                "incident_id": "INC-5003",
                "environment": "production",
                "status": "open",
                "severity": "Sev 1",
                "pages": [{"to": {"employee_id": "E1121"}}],
            }
        },
    }
    sev2_open = {
        "name": "get_incident",
        "ok": True,
        "arguments": {"incident_id": "INC-5004"},
        "result": {
            "record": {
                "incident_id": "INC-5004",
                "environment": "production",
                "status": "open",
                "severity": "Sev 2",
                "pages": [],
            }
        },
    }
    sev1_mitigated = {
        "name": "get_incident",
        "ok": True,
        "arguments": {"incident_id": "INC-5005"},
        "result": {
            "record": {
                "incident_id": "INC-5005",
                "environment": "production",
                "status": "mitigated",
                "severity": "Sev 1",
                "pages": [],
            }
        },
    }

    # Historical get_on_call(at=...) alone must NOT trigger.
    assert _find_unpaged_sev1_incidents([on_call_historical, open_sev1]) == ([], [])
    # Open Sev 1 without lead page triggers; owner-only page still requires lead page!
    assert _find_unpaged_sev1_incidents(
        [on_call, open_sev1, sev1_already_paged_owner_only, sev1_already_paged_lead, sev2_open, sev1_mitigated]
    ) == ([("INC-5001", "E1121"), ("INC-5002", "E1121")], [])
    # Paging the owner in a prior turn does NOT suppress paging the lead; paging the lead DOES.
    assert _find_unpaged_sev1_incidents(
        [on_call, open_sev1],
        prior_paged_incident_leads={("INC-5001", "E2208")},
    ) == ([("INC-5001", "E1121")], [])
    assert _find_unpaged_sev1_incidents(
        [on_call, open_sev1],
        prior_paged_incident_leads={("INC-5001", "E1121")},
    ) == ([], [])
    # Same-turn successful page to the lead suppresses duplicate nudge.
    assert _find_unpaged_sev1_incidents(
        [
            on_call,
            open_sev1,
            {"name": "page_employee", "ok": True, "arguments": {"incident_id": "INC-5001", "employee_id": "E1121"}, "result": {}},
        ]
    ) == ([], [])

    # list_incidents omits `pages`: qualifying in-scope open Sev 1 goes to `needs_verification`,
    # NOT `verified_unpaged`. Unrelated/historical/mitigated/Sev 2 entries are ignored.
    listed = {
        "name": "list_incidents",
        "ok": True,
        "arguments": {"status": "active"},
        "result": {
            "entries": [
                {"incident_id": "INC-6001", "environment": "production", "status": "open", "severity": "Sev 1", "service": "payments"},
                {"incident_id": "INC-6002", "environment": "production", "status": "open", "severity": "Sev 1", "service": "search"},
                {"incident_id": "INC-6003", "environment": "production", "status": "mitigated", "severity": "Sev 1", "service": "payments"},
                {"incident_id": "INC-6004", "environment": "production", "status": "open", "severity": "Sev 2", "service": "payments"},
                {"incident_id": "INC-6005", "environment": "staging", "status": "open", "severity": "Sev 1", "service": "payments"},
            ]
        },
    }
    diag_payments = {"name": "query_metrics", "ok": True, "arguments": {"service": "payments"}, "result": {}}
    # In-scope by service (payments) -> INC-6001 needs verification; unrelated search INC-6002 ignored.
    assert _find_unpaged_sev1_incidents([on_call, listed, diag_payments]) == ([], [("INC-6001", "E1121")])
    # In-scope by explicit mention in user message -> INC-6002 included too.
    assert _find_unpaged_sev1_incidents([on_call, listed], user_message="Check INC-6002 please.") == (
        [],
        [("INC-6002", "E1121")],
    )
    # Already verified via get_incident (with lead page) -> NOT re-flagged in needs_verification.
    verified_6001 = {
        "name": "get_incident",
        "ok": True,
        "arguments": {"incident_id": "INC-6001"},
        "result": {
            "record": {
                "incident_id": "INC-6001",
                "environment": "production",
                "status": "open",
                "severity": "Sev 1",
                "pages": [{"to": {"employee_id": "E1121"}}],
            }
        },
    }
    assert _find_unpaged_sev1_incidents([on_call, listed, diag_payments, verified_6001]) == ([], [])
