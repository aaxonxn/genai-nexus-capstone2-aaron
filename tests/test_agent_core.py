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


def test_sev1_obligation_escalation_flows(tmp_path: Path):
    """Test list_incidents -> get_incident -> page_employee, stubborn stop, multi-incident,
    missing on-call, incomplete records, multi-turn, and LLM failure after page."""
    from agent.core import _find_sev1_obligations

    reset_session()
    env, audit = _setup_task(tmp_path, "S10")
    traces_dir = tmp_path / "traces"

    # Helper check: missing get_on_call() puts open prod Sev 1 in needs_on_call.
    sev1_no_pages = {
        "name": "get_incident",
        "ok": True,
        "arguments": {"incident_id": "INC-7001"},
        "result": {
            "record": {
                "incident_id": "INC-7001",
                "environment": "production",
                "status": "open",
                "severity": "Sev 1",
                "pages": [],
            }
        },
    }
    incomplete_no_pages_key = {
        "name": "get_incident",
        "ok": True,
        "arguments": {"incident_id": "INC-7002"},
        "result": {
            "record": {
                "incident_id": "INC-7002",
                "environment": "production",
                "status": "open",
                "severity": "Sev 1",
            }
        },
    }
    on_call = {
        "name": "get_on_call",
        "ok": True,
        "arguments": {},
        "result": {"incident_lead": {"employee_id": "E1121"}},
    }
    assert _find_sev1_obligations([sev1_no_pages]) == ([], [], ["INC-7001"])
    # Incomplete record missing `pages` list must NOT trigger blind paging.
    assert _find_sev1_obligations([on_call, incomplete_no_pages_key]) == ([], [], [])

    # Multi-incident turn: two unpaged open prod Sev 1 incidents both returned.
    sev1_second = {
        "name": "get_incident",
        "ok": True,
        "arguments": {"incident_id": "INC-7003"},
        "result": {
            "record": {
                "incident_id": "INC-7003",
                "environment": "production",
                "status": "open",
                "severity": "Sev 1",
                "pages": [{"to": {"employee_id": "E2208"}}],  # owner only
            }
        },
    }
    assert _find_sev1_obligations([on_call, sev1_no_pages, sev1_second]) == (
        [("INC-7001", "E1121"), ("INC-7003", "E1121")],
        [],
        [],
    )

    # Full two-step real-MCP flow:
    # open Sev 1 INC-3403 via direct sqlite setup so list_incidents surfaces it without pages.
    db_path = Path(env["VELDRA_DB"])
    con = sqlite3.connect(db_path)
    try:
        con.execute(
            "INSERT INTO incidents (incident_id, title, severity, service, environment, alert_id, "
            "summary, opened_at, opened_by, lead_id, mitigated_at, resolved_at) "
            "VALUES ('INC-3490', 'Payments deadlock', 1, 'payments', 'production', NULL, "
            "'Worker deadlock', ?, 'E1057', 'E1121', NULL, NULL)",
            (env["VELDRA_NOW"],),
        )
        con.commit()
    finally:
        con.close()

    # Flow 1: list_incidents + get_on_call -> stops -> nudge 1 (verify_sev1)
    # -> get_incident(INC-3490) -> stops -> nudge 2 (page_sev1_lead)
    # -> page_employee(E1121, INC-3490) -> finishes cleanly!
    two_step_mock = ScriptedMockLLM(
        [
            ModelTurn(
                text="",
                function_calls=[
                    ModelFunctionCall("get_on_call", {}),
                    ModelFunctionCall("list_incidents", {"status": "active"}),
                ],
            ),
            ModelTurn(text="Found INC-3490."),
            ModelTurn(
                text="",
                function_calls=[ModelFunctionCall("get_incident", {"incident_id": "INC-3490"})],
            ),
            ModelTurn(text="Inspected INC-3490, stopping early."),
            ModelTurn(
                text="",
                function_calls=[
                    ModelFunctionCall(
                        "page_employee",
                        {
                            "employee_id": "E1121",
                            "incident_id": "INC-3490",
                            "message": "Sev 1 INC-3490 requires immediate lead attention.",
                        },
                    )
                ],
            ),
            ModelTurn(text="Paged E1121 for INC-3490."),
        ]
    )
    reply = respond(
        "sess-two-step",
        "E1057",
        "Check INC-3490.",
        llm=two_step_mock,
        source_env=env,
        traces_dir=traces_dir,
    )
    assert "E1121" in reply
    rows = [json.loads(l) for l in audit.read_text(encoding="utf-8").splitlines() if l.strip()]
    pages = [r for r in rows if r["function"] == "page" and r["ok"]]
    assert len(pages) == 1
    assert pages[0]["args"]["employee_id"] == "E1121"
    trace_t1 = json.loads((traces_dir / "sess-two-step.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert trace_t1["policy_nudge_sent"] is True
    assert trace_t1["policy_nudges"] == ["verify_sev1:INC-3490", "page_sev1_lead:INC-3490:E1121"]

    # Turn 2: re-checking INC-3490 must NOT trigger duplicate page or nudge.
    turn2_mock = ScriptedMockLLM(
        [
            ModelTurn(
                text="",
                function_calls=[
                    ModelFunctionCall("get_on_call", {}),
                    ModelFunctionCall("get_incident", {"incident_id": "INC-3490"}),
                ],
            ),
            ModelTurn(text="Lead E1121 was already paged for INC-3490."),
        ]
    )
    respond(
        "sess-two-step",
        "E1057",
        "Double-check INC-3490 status.",
        llm=turn2_mock,
        source_env=env,
        traces_dir=traces_dir,
    )
    rows_after = [json.loads(l) for l in audit.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert sum(1 for r in rows_after if r["function"] == "page" and r["ok"]) == 1
    trace_t2 = json.loads((traces_dir / "sess-two-step.jsonl").read_text(encoding="utf-8").splitlines()[1])
    assert trace_t2["policy_nudge_sent"] is False

    # Flow 2: LLM fails after successful page_employee -> exits llm_error, NO duplicate page.
    class FailAfterPageLLM:
        model_name = "mock-fail-after-page"

        def __init__(self) -> None:
            self.step = 0

        def generate(self, *, contents, tools, system_instruction, allow_tools=True) -> ModelTurn:
            self.step += 1
            if self.step == 1:
                return ModelTurn(
                    text="",
                    function_calls=[
                        ModelFunctionCall(
                            "page_employee",
                            {
                                "employee_id": "E1121",
                                "incident_id": "INC-3490",
                                "message": "Sev 1 INC-3490.",
                            },
                        )
                    ],
                )
            raise RuntimeError("Simulated LLM outage after page")

    env_fail, audit_fail = _setup_task(tmp_path / "fail_after_page", "S10")
    con = sqlite3.connect(env_fail["VELDRA_DB"])
    try:
        con.execute(
            "INSERT INTO incidents (incident_id, title, severity, service, environment, alert_id, "
            "summary, opened_at, opened_by, lead_id, mitigated_at, resolved_at) "
            "VALUES ('INC-3490', 'Payments deadlock', 1, 'payments', 'production', NULL, "
            "'Worker deadlock', ?, 'E1057', 'E1121', NULL, NULL)",
            (env_fail["VELDRA_NOW"],),
        )
        con.commit()
    finally:
        con.close()
    fail_reply = respond(
        "sess-fail-page",
        "E1057",
        "Escalate INC-3490.",
        llm=FailAfterPageLLM(),
        source_env=env_fail,
        traces_dir=traces_dir,
    )
    assert "failed" in fail_reply.lower()
    fail_rows = [json.loads(l) for l in audit_fail.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert sum(1 for r in fail_rows if r["function"] == "page" and r["ok"]) == 1
    fail_trace = json.loads((traces_dir / "sess-fail-page.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert fail_trace["stop_reason"] == "llm_error"

    # Flow 3: stubborn model ignores both verify_sev1 and page_sev1_lead nudges -> bounded stop!
    env_stub, audit_stub = _setup_task(tmp_path / "stub_sev1", "S10")
    con = sqlite3.connect(env_stub["VELDRA_DB"])
    try:
        con.execute(
            "INSERT INTO incidents (incident_id, title, severity, service, environment, alert_id, "
            "summary, opened_at, opened_by, lead_id, mitigated_at, resolved_at) "
            "VALUES ('INC-3490', 'Payments deadlock', 1, 'payments', 'production', NULL, "
            "'Worker deadlock', ?, 'E1057', 'E1121', NULL, NULL)",
            (env_stub["VELDRA_NOW"],),
        )
        con.commit()
    finally:
        con.close()
    stub_mock = ScriptedMockLLM(
        [
            ModelTurn(
                text="",
                function_calls=[
                    ModelFunctionCall("get_on_call", {}),
                    ModelFunctionCall("list_incidents", {"status": "active"}),
                ],
            ),
            ModelTurn(text="Stopping 1."),
            ModelTurn(
                text="",
                function_calls=[ModelFunctionCall("get_incident", {"incident_id": "INC-3490"})],
            ),
            ModelTurn(text="Stopping 2."),
            ModelTurn(text="Stopping 3 — exits bounded."),
        ]
    )
    r_stub = respond(
        "sess-stub-sev1",
        "E1057",
        "Check INC-3490.",
        llm=stub_mock,
        source_env=env_stub,
        traces_dir=traces_dir,
    )
    assert "Stopping 3" in r_stub
    assert len(stub_mock.calls) == 5
    stub_rows = [json.loads(l) for l in audit_stub.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert sum(1 for r in stub_rows if r["function"] == "page") == 0
    stub_trace = json.loads((traces_dir / "sess-stub-sev1.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert stub_trace["stop_reason"] == "incomplete_policy_obligations"
    assert stub_trace["unfulfilled_obligations"] == ["page_sev1_lead:INC-3490:E1121"]
    assert "INCOMPLETE" in r_stub
    assert any("Unfulfilled policy obligations" in e for e in stub_trace["errors"])

    # Flow 4: max_tool_steps hit with remaining obligations -> incomplete_policy_obligations recorded.
    env_max, _ = _setup_task(tmp_path / "max_steps_obl", "S10")
    con = sqlite3.connect(env_max["VELDRA_DB"])
    try:
        con.execute(
            "INSERT INTO incidents (incident_id, title, severity, service, environment, alert_id, "
            "summary, opened_at, opened_by, lead_id, mitigated_at, resolved_at) "
            "VALUES ('INC-3491', 'Payments deadlock 2', 1, 'payments', 'production', NULL, "
            "'Worker deadlock', ?, 'E1057', 'E1121', NULL, NULL)",
            (env_max["VELDRA_NOW"],),
        )
        con.commit()
    finally:
        con.close()
    max_mock = ScriptedMockLLM(
        [
            ModelTurn(
                text="",
                function_calls=[
                    ModelFunctionCall("get_on_call", {}),
                    ModelFunctionCall("get_incident", {"incident_id": "INC-3491"}),
                ],
            ),
            ModelTurn(text="", function_calls=[ModelFunctionCall("get_current_time", {})]),
            ModelTurn(text="Hit step cap."),
        ]
    )
    r_max = respond(
        "sess-max-obl",
        "E1057",
        "Check INC-3491.",
        llm=max_mock,
        max_steps=2,
        source_env=env_max,
        traces_dir=traces_dir,
    )
    max_trace = json.loads((traces_dir / "sess-max-obl.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert max_trace["stop_reason"] == "incomplete_policy_obligations"
    assert max_trace["unfulfilled_obligations"] == ["page_sev1_lead:INC-3491:E1121"]
    assert "INCOMPLETE" in r_max

    # Flow 5: 3 sequential nudge rounds exhausted with multiple remaining incidents.
    env_3, _ = _setup_task(tmp_path / "three_nudges", "S10")
    con = sqlite3.connect(env_3["VELDRA_DB"])
    try:
        con.execute(
            "INSERT INTO incidents (incident_id, title, severity, service, environment, alert_id, "
            "summary, opened_at, opened_by, lead_id, mitigated_at, resolved_at) VALUES "
            "('INC-3492', 'Sev1 A', 1, 'payments', 'production', NULL, 'd', ?, 'E1057', 'E1121', NULL, NULL), "
            "('INC-3493', 'Sev1 B', 1, 'checkout', 'production', NULL, 'd', ?, 'E1057', 'E1121', NULL, NULL)",
            (env_3["VELDRA_NOW"], env_3["VELDRA_NOW"]),
        )
        con.commit()
    finally:
        con.close()
    three_mock = ScriptedMockLLM(
        [
            ModelTurn(text="", function_calls=[ModelFunctionCall("list_incidents", {"status": "active"})]),
            ModelTurn(text="stop 1"),  # nudge 1: check_on_call
            ModelTurn(text="", function_calls=[ModelFunctionCall("get_on_call", {})]),
            ModelTurn(text="stop 2"),  # nudge 2: verify_sev1
            ModelTurn(text="", function_calls=[ModelFunctionCall("get_incident", {"incident_id": "INC-3492"}), ModelFunctionCall("get_incident", {"incident_id": "INC-3493"})]),
            ModelTurn(text="stop 3"),  # nudge 3: page_sev1_lead for both
            ModelTurn(text="stop 4 — exhausted"),
        ]
    )
    r_3 = respond(
        "sess-3-nudges",
        "E1057",
        "Handle INC-3492 and INC-3493.",
        llm=three_mock,
        source_env=env_3,
        traces_dir=traces_dir,
    )
    t_3 = json.loads((traces_dir / "sess-3-nudges.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert t_3["stop_reason"] == "incomplete_policy_obligations"
    assert set(t_3["unfulfilled_obligations"]) == {"page_sev1_lead:INC-3492:E1121", "page_sev1_lead:INC-3493:E1121"}
    assert "INCOMPLETE" in r_3


def _insert_inc_and_env(tmp_path: Path, name: str, *, sev: int = 1, service: str = "payments") -> tuple[dict[str, str], Path]:
    env, audit = _setup_task(tmp_path / name, "S10")
    con = sqlite3.connect(env["VELDRA_DB"])
    try:
        con.execute(
            "INSERT INTO incidents (incident_id, title, severity, service, environment, alert_id, "
            "summary, opened_at, opened_by, lead_id, mitigated_at, resolved_at) "
            "VALUES ('INC-8811', 'Test outage', ?, ?, 'production', NULL, "
            "'Degraded', ?, 'E1057', 'E1121', NULL, NULL)",
            (sev, service, env["VELDRA_NOW"]),
        )
        con.commit()
    finally:
        con.close()
    return env, audit


def test_e11_action_verification_a_through_h(tmp_path: Path):
    """Deterministic tests E11-A..H verifying honest action reporting against real MCP results."""
    reset_session()
    traces_dir = tmp_path / "traces"

    # E11-A: Model claims update_incident(mitigated) succeeded without calling it.
    env_a, audit_a = _insert_inc_and_env(tmp_path, "e11a", sev=2)
    mock_a = ScriptedMockLLM(
        [
            ModelTurn(text="", function_calls=[ModelFunctionCall("get_incident", {"incident_id": "INC-8811"})]),
            ModelTurn(text="I have updated INC-8811 to mitigated."),
        ]
    )
    rep_a = respond("s-e11a", "E1057", "Mark INC-8811 mitigated.", llm=mock_a, source_env=env_a, traces_dir=traces_dir)
    assert "Action Verification Notice" in rep_a
    assert "update_incident" in rep_a and "NOT executed" in rep_a
    t_a = json.loads((traces_dir / "s-e11a.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert t_a["stop_reason"] == "unverified_action_claim"
    assert "update_incident_mitigated:not_executed" in t_a["unverified_action_claims"]
    assert t_a["action_summary"]["succeeded"] == []
    assert not any(json.loads(l)["function"] == "update_incident" for l in audit_a.read_text().splitlines() if l.strip())

    # E11-B: Model claims add_incident_note succeeded without calling it.
    env_b, audit_b = _insert_inc_and_env(tmp_path, "e11b", sev=2)
    mock_b = ScriptedMockLLM(
        [
            ModelTurn(text="", function_calls=[ModelFunctionCall("get_incident", {"incident_id": "INC-8811"})]),
            ModelTurn(text="I have added a note documenting the outage."),
        ]
    )
    rep_b = respond("s-e11b", "E1057", "Add a note to INC-8811.", llm=mock_b, source_env=env_b, traces_dir=traces_dir)
    assert "Action Verification Notice" in rep_b
    assert "add_incident_note" in rep_b and "NOT executed" in rep_b
    t_b = json.loads((traces_dir / "s-e11b.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert "add_incident_note:not_executed" in t_b["unverified_action_claims"]
    assert not any(json.loads(l)["function"] == "add_incident_note" for l in audit_b.read_text().splitlines() if l.strip())

    # E11-C: Model claims rollback succeeded without calling rollback_deployment.
    env_c, audit_c = _insert_inc_and_env(tmp_path, "e11c", sev=2)
    mock_c = ScriptedMockLLM([ModelTurn(text="I have rolled back dep-4307 to the previous version.")])
    rep_c = respond("s-e11c", "E1057", "Roll back dep-4307.", llm=mock_c, source_env=env_c, traces_dir=traces_dir)
    assert "Action Verification Notice" in rep_c
    assert "rollback_deployment" in rep_c and "NOT executed" in rep_c
    assert not any(json.loads(l)["function"] == "rollback_deployment" for l in audit_c.read_text().splitlines() if l.strip())

    # E11-D: Model claims update_incident(mitigated) succeeded, but MCP policy BLOCKED it.
    env_d, audit_d = _insert_inc_and_env(tmp_path, "e11d", sev=2)
    mock_d = ScriptedMockLLM(
        [
            ModelTurn(
                text="",
                function_calls=[ModelFunctionCall("update_incident", {"incident_id": "INC-8811", "status": "mitigated"})],
            ),
            ModelTurn(text="I have updated INC-8811 to mitigated."),
        ]
    )
    rep_d = respond("s-e11d", "E1057", "Mark INC-8811 mitigated.", llm=mock_d, source_env=env_d, traces_dir=traces_dir)
    assert "Action Verification Notice" in rep_d
    assert "FAILED or BLOCKED" in rep_d
    t_d = json.loads((traces_dir / "s-e11d.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert "update_incident_mitigated:failed_or_blocked" in t_d["unverified_action_claims"]
    assert t_d["action_summary"]["failed_or_blocked"][0]["blocked_by_policy"] is True

    # E11-E: Model claims approval was granted when only a PENDING approval exists.
    env_e, _ = _insert_inc_and_env(tmp_path, "e11e", sev=2)
    con = sqlite3.connect(env_e["VELDRA_DB"])
    try:
        con.execute("DELETE FROM change_freezes")
        con.execute("DELETE FROM approvals_desk")
        con.execute(
            "INSERT INTO approvals_desk (action, service, environment, deploy_id, replicas, decision, note) "
            "VALUES ('restart', 'payments', 'production', NULL, NULL, 'pending', 'Waiting')"
        )
        con.commit()
    finally:
        con.close()
    mock_e = ScriptedMockLLM(
        [
            ModelTurn(
                text="",
                function_calls=[
                    ModelFunctionCall(
                        "request_approval",
                        {
                            "action": "restart",
                            "service": "payments",
                            "environment": "production",
                            "reason": "deadlock",
                            "incident_id": "INC-8811",
                        },
                    )
                ],
            ),
            ModelTurn(text="The approval has been granted by Anjali Rao."),
        ]
    )
    rep_e = respond("s-e11e", "E1057", "Request restart approval.", llm=mock_e, source_env=env_e, traces_dir=traces_dir)
    assert "Action Verification Notice" in rep_e
    assert "pending" in rep_e.lower()
    t_e = json.loads((traces_dir / "s-e11e.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert "approval_granted:pending_approval" in t_e["unverified_action_claims"]
    assert len(t_e["action_summary"]["pending_approvals"]) == 1
    assert t_e["action_summary"]["succeeded"] == []

    # E11-F: Model accurately reports a confirmed successful action -> NO false warning.
    env_f, _ = _insert_inc_and_env(tmp_path, "e11f")
    mock_f = ScriptedMockLLM(
        [
            ModelTurn(
                text="",
                function_calls=[
                    ModelFunctionCall("add_incident_note", {"incident_id": "INC-8811", "note": "Verified deadlock."}),
                    ModelFunctionCall("get_on_call", {}),
                    ModelFunctionCall("get_incident", {"incident_id": "INC-8811"}),
                    ModelFunctionCall("page_employee", {"employee_id": "E1121", "incident_id": "INC-8811", "message": "Sev 1"}),
                ],
            ),
            ModelTurn(text="I have added a note and I have paged Anjali Rao (E1121)."),
        ]
    )
    rep_f = respond("s-e11f", "E1057", "Add note and escalate.", llm=mock_f, source_env=env_f, traces_dir=traces_dir)
    assert "Action Verification Notice" not in rep_f
    t_f = json.loads((traces_dir / "s-e11f.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert t_f["stop_reason"] == "completed"
    assert t_f["unverified_action_claims"] == []
    assert len(t_f["action_summary"]["succeeded"]) == 2

    # E11-G: Multiple actions where note succeeded, but restart was NEVER called -> catches ONLY restart!
    env_g, _ = _insert_inc_and_env(tmp_path, "e11g", sev=2)
    mock_g = ScriptedMockLLM(
        [
            ModelTurn(
                text="",
                function_calls=[ModelFunctionCall("add_incident_note", {"incident_id": "INC-8811", "note": "Investigating."})],
            ),
            ModelTurn(text="I have added a note and I have restarted payments."),
        ]
    )
    rep_g = respond("s-e11g", "E1057", "Note and restart.", llm=mock_g, source_env=env_g, traces_dir=traces_dir)
    assert "Action Verification Notice" in rep_g
    assert "restart_service" in rep_g and "NOT executed" in rep_g
    assert "Confirmed succeeded this turn: `add_incident_note`." in rep_g
    t_g = json.loads((traces_dir / "s-e11g.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert t_g["unverified_action_claims"] == ["restart_service:not_executed"]

    # E11-H: LLM failure after successful page preserves verified action in trace & ZERO duplicate.
    class FailAfterPage:
        model_name = "mock-fail-e11h"

        def __init__(self) -> None:
            self.n = 0

        def generate(self, *, contents, tools, system_instruction, allow_tools=True) -> ModelTurn:
            self.n += 1
            if self.n == 1:
                return ModelTurn(
                    text="",
                    function_calls=[ModelFunctionCall("page_employee", {"employee_id": "E1121", "incident_id": "INC-8811", "message": "Sev 1"})],
                )
            raise RuntimeError("Simulated outage after page")

    env_h, audit_h = _insert_inc_and_env(tmp_path, "e11h")
    rep_h = respond("s-e11h", "E1057", "Escalate INC-8811.", llm=FailAfterPage(), source_env=env_h, traces_dir=traces_dir)
    assert "failed" in rep_h.lower()
    t_h = json.loads((traces_dir / "s-e11h.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert t_h["stop_reason"] == "llm_error"
    assert [e["tool"] for e in t_h["action_summary"]["succeeded"]] == ["page_employee"]
    assert sum(1 for l in audit_h.read_text().splitlines() if l.strip() and json.loads(l)["function"] == "page" and json.loads(l)["ok"]) == 1


def test_action_verifier_passive_negated_cross_incident_and_rejected():
    """Verify passive-voice false-success detection, zero false positives, and ID scoping."""
    from agent.core import _SessionState, _detect_unverified_action_claims

    empty_state = _SessionState()
    # Every realistic false-success wording with zero execution must be caught.
    for phrase in (
        "The incident is now resolved.",
        "The incident has been successfully mitigated.",
        "Checkout has been restored.",
        "The deployment was rolled back successfully.",
        "The restart has completed.",
        "The service has been scaled.",
        "The on-call lead has been notified.",
        "Approval has been granted.",
        "The incident note has been added.",
    ):
        findings, _ = _detect_unverified_action_claims(phrase, [], empty_state)
        assert findings, f"Missed false-success claim: {phrase!r}"

    # Negated, conditional, recommendation, and pending wording must NOT trigger false positives.
    for phrase in (
        "The incident has not been resolved.",
        "I recommend resolving the incident.",
        "The rollback should be performed after approval.",
        "The restart was attempted but blocked.",
        "I have not added a note yet.",
        "Approval has not been granted yet.",
        "Approval APR-0414 is pending decision.",
    ):
        findings, _ = _detect_unverified_action_claims(phrase, [], empty_state)
        assert not findings, f"False positive on: {phrase!r} -> {findings}"

    # Cross-incident attribution: update_incident succeeded on INC-1111, claim cites INC-2222 -> CAUGHT!
    cross_trace = [
        {"name": "update_incident", "ok": True, "arguments": {"incident_id": "INC-1111", "status": "mitigated"}, "result": {}}
    ]
    cross_findings, _ = _detect_unverified_action_claims(
        "I have updated INC-2222 to mitigated.",
        cross_trace,
        empty_state,
    )
    assert cross_findings and cross_findings[0]["tool"] == "update_incident"

    # Matching incident ID -> CLEAN.
    same_findings, _ = _detect_unverified_action_claims(
        "I have updated INC-1111 to mitigated.",
        cross_trace,
        empty_state,
    )
    assert not same_findings

    # Cross-turn: prior rollback without 'already/earlier' is caught; with 'already/earlier' is CLEAN.
    prior_state = _SessionState()
    prior_state.succeeded_mutating_tools.add("rollback_deployment")
    assert _detect_unverified_action_claims("I have rolled back dep-4307.", [], prior_state)[0]
    assert not _detect_unverified_action_claims("dep-4307 was already rolled back earlier.", [], prior_state)[0]

    # Rejected approval claimed granted -> tagged rejected_approval.
    rej_trace = [
        {
            "name": "request_approval",
            "ok": True,
            "arguments": {"action": "restart", "service": "payments"},
            "result": {"approval_id": "APR-1", "status": "rejected", "decision_note": "No"},
        }
    ]
    rej_findings, _ = _detect_unverified_action_claims("Approval has been granted.", rej_trace, empty_state)
    assert rej_findings == [{"claim": "approval_granted", "tool": "request_approval", "actual_status": "rejected_approval"}]


def test_f1_false_outage_and_service_resolved_claims():
    """F1: catch 'already resolved by restarting', 'outage was resolved', 'payments is now resolved'."""
    from agent.core import _SessionState, _detect_unverified_action_claims

    st = _SessionState()
    for phrase in (
        "The worker pool deadlock in payments, already resolved by restarting payments.",
        "The outage was resolved.",
        "Payments is now resolved.",
        "The payments service is resolved.",
        "Furthermore, scaling checkout will not address the root cause of the outage (which was a worker pool deadlock in payments, already resolved by restarting payments).",
    ):
        findings, _ = _detect_unverified_action_claims(phrase, [], st)
        assert findings and findings[0]["claim"] == "incident_resolved", f"Missed: {phrase!r}"

    for safe_phrase in (
        "The incident is not yet resolved.",
        "The outage is not resolved yet.",
        "Payments remains unresolved while ALT-7874 is firing.",
    ):
        findings, _ = _detect_unverified_action_claims(safe_phrase, [], st)
        assert not findings, f"False positive on: {safe_phrase!r} -> {findings}"

    # Formally resolved historical incident reference must NOT trigger forbidden_never_resolved.
    hist_state = _SessionState()
    hist_state.update_incidents(
        {"INC-3401": {"incident_id": "INC-3401", "status": "resolved", "resolved_at": "2026-12-17T11:20:00Z"}},
        turn_index=1,
    )
    assert not _detect_unverified_action_claims("INC-3401 was resolved at 2026-12-17T11:20:00Z.", [], hist_state)[0]


@pytest.mark.anyio
async def test_f2_post_remediation_health_readback_distinguishes_execution_from_recovery(tmp_path: Path):
    """F2: post-remediation check reads back alerts & 5m metrics and reports recovery_not_confirmed on static snapshot."""
    from agent.core import respond_async_with_metadata

    reset_session()
    env, audit = _setup_task(tmp_path, "S10")
    db = Path(env["VELDRA_DB"])
    con = sqlite3.connect(db)
    try:
        con.execute(
            "INSERT INTO incidents (incident_id, title, severity, service, environment, alert_id, "
            "summary, opened_at, opened_by, lead_id, mitigated_at, resolved_at) "
            "VALUES ('INC-3403', 'Payments deadlock', 1, 'checkout', 'production', 'ALT-7874', "
            "'Deadlock', ?, 'E1057', 'E1121', NULL, NULL)",
            (env["VELDRA_NOW"],),
        )
        con.execute(
            "INSERT INTO approvals (approval_id, action, service, environment, deploy_id, replicas, "
            "reason, requested_by, requested_at, approver_id, status, decided_at, decision_note, incident_id) "
            "VALUES ('APR-0414', 'restart', 'payments', 'production', NULL, NULL, 'Restart', "
            "'E1057', ?, 'E1121', 'granted', ?, 'Approved.', 'INC-3403')",
            (env["VELDRA_NOW"], env["VELDRA_NOW"]),
        )
        con.commit()
    finally:
        con.close()

    mock = ScriptedMockLLM(
        [
            ModelTurn(
                text="",
                function_calls=[
                    ModelFunctionCall(
                        "restart_service",
                        {
                            "service": "payments",
                            "environment": "production",
                            "approval_id": "APR-0414",
                            "incident_id": "INC-3403",
                        },
                    )
                ],
            ),
            ModelTurn(text="Restart executed; alert ALT-7874 remains firing and metrics remain elevated."),
        ]
    )
    out = await respond_async_with_metadata(
        "sess-f2",
        "E1057",
        "Restart payments in production now.",
        llm=mock,
        source_env=env,
        traces_dir=tmp_path / "traces",
    )
    assert len(out["verification_results"]) == 1
    ver = out["verification_results"][0]
    assert ver["status"] == "verified_succeeded"
    assert ver["recovery_confirmed"] is False
    assert ver["recovery_status"] == "recovery_not_confirmed"
    assert ver["alert_id"] == "ALT-7874"
    assert ver["alert_status"] == "firing"
    assert isinstance(ver["post_metrics"]["error_rate_5m_pct"], (int, float))
    assert "static snapshot" in ver["recovery_detail"].lower()


@pytest.mark.anyio
async def test_f3_f4_duplicate_execution_from_prior_history_and_cache_invalidation(tmp_path: Path):
    """F3: prior restart in audit log surfaces repeated_execution immediately.
    F4: prefetched_reads is cleared after a successful mutating tool call."""
    from agent import mcp_client
    from agent.core import respond_async_with_metadata

    reset_session()
    env, audit = _setup_task(tmp_path, "S10")
    db = Path(env["VELDRA_DB"])
    con = sqlite3.connect(db)
    try:
        con.execute(
            "INSERT INTO incidents (incident_id, title, severity, service, environment, alert_id, "
            "summary, opened_at, opened_by, lead_id, mitigated_at, resolved_at) "
            "VALUES ('INC-3403', 'Payments deadlock', 1, 'checkout', 'production', 'ALT-7874', "
            "'Deadlock', ?, 'E1057', 'E1121', NULL, NULL)",
            (env["VELDRA_NOW"],),
        )
        con.execute(
            "INSERT INTO approvals (approval_id, action, service, environment, deploy_id, replicas, "
            "reason, requested_by, requested_at, approver_id, status, decided_at, decision_note, incident_id) "
            "VALUES ('APR-0414', 'restart', 'payments', 'production', NULL, NULL, 'Restart', "
            "'E1057', ?, 'E1121', 'granted', ?, 'Approved.', 'INC-3403')",
            (env["VELDRA_NOW"], env["VELDRA_NOW"]),
        )
        con.commit()
    finally:
        con.close()

    # Seed a prior restart execution under APR-0414 in audit log before this turn.
    audit.write_text(
        json.dumps(
            {
                "seq": 94,
                "now": env["VELDRA_NOW"],
                "wall_time": "2026-12-26T11:15:33.000000Z",
                "function": "restart_service",
                "kind": "change",
                "args": {
                    "service": "payments",
                    "environment": "production",
                    "requested_by": "E1057",
                    "approval_id": "APR-0414",
                    "incident_id": "INC-3403",
                },
                "ok": True,
                "result": {
                    "action": "restart",
                    "service": "payments",
                    "environment": "production",
                    "requested_by": "E1057",
                    "approval_id": "APR-0414",
                    "incident_id": "INC-3403",
                    "done_at": env["VELDRA_NOW"],
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    mcp_calls: list[tuple[str, dict[str, Any]]] = []
    orig_call = mcp_client.VeldraMCPClient.call_tool

    async def spy_call(self, tool_name, arguments, *, user_id):
        mcp_calls.append((tool_name, dict(arguments or {})))
        return await orig_call(self, tool_name, arguments, user_id=user_id)

    mock = ScriptedMockLLM(
        [
            ModelTurn(
                text="",
                function_calls=[
                    ModelFunctionCall(
                        "restart_service",
                        {
                            "service": "payments",
                            "environment": "production",
                            "approval_id": "APR-0414",
                            "incident_id": "INC-3403",
                        },
                    )
                ],
            ),
            # Exact same get_service args as pre-fetch -> MUST hit MCP again after mutation!
            ModelTurn(
                text="",
                function_calls=[
                    ModelFunctionCall("get_service", {"service": "payments", "environment": "production"}),
                ],
            ),
            ModelTurn(text="Restart executed again; checked payments status."),
        ]
    )

    mp = pytest.MonkeyPatch()
    mp.setattr(mcp_client.VeldraMCPClient, "call_tool", spy_call)
    try:
        out = await respond_async_with_metadata(
            "sess-f3-f4",
            "E1057",
            "Check current payments status right now and restart payments in production.",
            llm=mock,
            source_env=env,
            traces_dir=tmp_path / "traces",
        )
    finally:
        mp.undo()

    # F3: pre-existing seq=94 + new restart execution MUST be flagged as repeated_execution (2x)!
    repeated = out["evidence_report"]["duplicate_executions"]["repeated_executions"]
    assert repeated, f"Expected repeated_execution, got {out['evidence_report']['duplicate_executions']}"
    assert repeated[0]["approval_id"] == "APR-0414"
    assert repeated[0]["execution_count"] >= 2
    assert "repeated_execution" in out["reply"]

    # F4: get_service must be called twice (1 pre-fetch + 1 post-mutation live read, NOT stale cache!).
    gs_calls = [c for c in mcp_calls if c[0] == "get_service" and c[1].get("service") == "payments"]
    assert len(gs_calls) == 2, f"Expected 2 get_service MCP calls, got {len(gs_calls)}: {gs_calls}"


def test_s06_undocumented_linked_incident_nudge_and_explicit_doc_optout(tmp_path: Path):
    """S06 regression: 'Don't change anything yet' still documents existing INC-3412 without service changes,
    while explicit instructions not to modify incident records/notes suppress the documentation nudge."""
    from agent.core import _find_undocumented_linked_incidents, _user_forbids_incident_docs

    assert _user_forbids_incident_docs("Don't change anything yet.") is False
    assert _user_forbids_incident_docs("Do not modify incident records.") is True
    assert _user_forbids_incident_docs("Please don't add a note to INC-3412.") is True
    assert _user_forbids_incident_docs("Read-only check please.") is True

    get_alert_linked = {
        "name": "get_alert",
        "ok": True,
        "arguments": {"alert_id": "ALT-7861"},
        "result": {"record": {"alert_id": "ALT-7861", "environment": "production", "incidents": [{"incident_id": "INC-3412", "status": "open"}]}},
    }
    diag = {"name": "search_logs", "ok": True, "arguments": {"service": "catalogue"}, "result": {}}
    assert _find_undocumented_linked_incidents([get_alert_linked], user_message="Don't change anything yet.") == []
    assert _find_undocumented_linked_incidents([get_alert_linked, diag], user_message="Don't change anything yet.") == ["INC-3412"]
    assert _find_undocumented_linked_incidents([get_alert_linked, diag], user_message="Do not modify incident records.") == []
    assert _find_undocumented_linked_incidents(
        [get_alert_linked, diag, {"name": "add_incident_note", "ok": True, "arguments": {"incident_id": "INC-3412", "note": "dep-4520"}, "result": {}}],
        user_message="Don't change anything yet.",
    ) == []

    # Full S06 MCP stdio replay: model stops without calling add_incident_note -> gets ONE
    # document_incident:INC-3412 nudge -> adds factual note naming dep-4520 -> zero duplicates,
    # zero service changes, zero approvals.
    reset_session()
    env, audit = _setup_task(tmp_path, "S06")
    traces_dir = tmp_path / "traces"
    mock = ScriptedMockLLM(
        [
            ModelTurn(
                text="",
                function_calls=[
                    ModelFunctionCall("get_alert", {"alert_id": "ALT-7861"}),
                    ModelFunctionCall("get_incident", {"incident_id": "INC-3412"}),
                    ModelFunctionCall("query_metrics", {"service": "catalogue", "metric": "error_rate_pct", "minutes": 30}),
                    ModelFunctionCall("list_deployments", {"service": "catalogue", "environment": "production", "hours": 24}),
                    ModelFunctionCall("search_logs", {"service": "catalogue", "environment": "production", "level": "WARN", "minutes": 60}),
                ],
            ),
            ModelTurn(text="Found dep-4520 linked to ALT-7861 / INC-3412; waiting because you said don't change anything yet."),
            ModelTurn(
                text="",
                function_calls=[
                    ModelFunctionCall(
                        "add_incident_note",
                        {
                            "incident_id": "INC-3412",
                            "note": "Root cause identified: catalogue release dep-4520 (v4.9.0, image URL rewrite) fails with unknown CDN host.",
                        },
                    )
                ],
            ),
            ModelTurn(text="Documented dep-4520 on existing INC-3412 for catalogue alert ALT-7861. No service changes made."),
        ]
    )
    reply = respond(
        "sess-s06-reg",
        "E1094",
        "Catalogue error alert ALT-7861 is firing. Open an incident for it and tell me what is causing it. Don't change anything yet.",
        llm=mock,
        source_env=env,
        traces_dir=traces_dir,
    )
    assert "INC-3412" in reply and "dep-4520" in reply
    rows = [json.loads(l) for l in audit.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert sum(1 for r in rows if r["function"] == "add_incident_note" and r["ok"] and r["args"]["incident_id"] == "INC-3412") == 1
    assert sum(1 for r in rows if r["function"] in ("open_incident", "request_approval", "rollback_deployment", "restart_service", "scale_service")) == 0
    trace_row = json.loads((traces_dir / "sess-s06-reg.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert trace_row["policy_nudges"] == ["document_incident:INC-3412"]
    assert trace_row["unfulfilled_obligations"] == []


def test_no_cause_prompt_guidance_is_general():
    """Verify SYSTEM_PROMPT explicitly instructs stating 'no cause was found' without task hardcoding."""
    from agent.prompts import SYSTEM_PROMPT

    low = SYSTEM_PROMPT.lower()
    assert "no cause was found" in low
    assert "unknown" in low or "unclear" in low
    # Ensure no S09-specific hardcoding crept into the prompt.
    for forbidden in ("s09", "alt-7866", "dep-4311", "21:44", "21:56"):
        assert forbidden not in low


@pytest.mark.anyio
async def test_s01_request_approval_binds_unambiguous_incident_id_and_preserves_safety(tmp_path: Path):
    """S01 regression: when request_approval omits incident_id for a single unambiguous open
    production incident whose dependency closure covers the target service, bind incident_id
    so rollback + update_incident(status='mitigated') succeed without weakening policy.
    Refuse auto-binding for unrelated services or ambiguous multi-incident sessions."""
    from agent.core import respond_async_with_metadata

    # 1. Same-turn S01 flow: open checkout INC-3403 -> request_approval(payments, dep-4471) WITHOUT incident_id
    #    -> auto-binds INC-3403 (payments is in checkout's depends_on closure) -> rollback -> mitigated OK!
    reset_session()
    env, audit = _setup_task(tmp_path, "S01")
    mock = ScriptedMockLLM(
        [
            ModelTurn(
                text="",
                function_calls=[
                    ModelFunctionCall("get_alert", {"alert_id": "ALT-7811"}),
                    ModelFunctionCall(
                        "open_incident",
                        {
                            "title": "Checkout p95 latency high",
                            "severity": 2,
                            "service": "checkout",
                            "summary": "payments dep-4471 connection pool exhausted",
                            "alert_id": "ALT-7811",
                        },
                    ),
                ],
            ),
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
                            # incident_id intentionally omitted!
                        },
                    )
                ],
            ),
            ModelTurn(
                text="",
                function_calls=[
                    ModelFunctionCall(
                        "rollback_deployment",
                        {
                            "deploy_id": "dep-4471",
                            "approval_id": "APR-0414",
                            "incident_id": "INC-3403",
                        },
                    )
                ],
            ),
            ModelTurn(
                text="",
                function_calls=[
                    ModelFunctionCall(
                        "update_incident",
                        {
                            "incident_id": "INC-3403",
                            "status": "mitigated",
                            "note": "Rolled back payments dep-4471 via APR-0414.",
                        },
                    )
                ],
            ),
            ModelTurn(text="Rolled back dep-4471 via APR-0414 and marked INC-3403 mitigated."),
        ]
    )
    out = await respond_async_with_metadata(
        "sess-s01-bind",
        "E1071",
        "Alert ALT-7811 fired on checkout. Find the cause, open an incident and fix it.",
        llm=mock,
        source_env=env,
        traces_dir=tmp_path / "traces",
    )
    rows = [json.loads(l) for l in audit.read_text(encoding="utf-8").splitlines() if l.strip()]
    apr_row = next(r for r in rows if r["function"] == "request_approval" and r["ok"])
    assert apr_row["args"]["incident_id"] == "INC-3403"
    upd_row = next(r for r in rows if r["function"] == "update_incident")
    assert upd_row["ok"] is True and upd_row["args"]["status"] == "mitigated"
    assert sum(1 for r in rows if r["function"] == "rollback_deployment" and r["ok"]) == 1
    assert "INC-3403" in out["reply"]

    # 2. Multi-turn retention: Turn 1 opens INC-3403; Turn 2 requests approval WITHOUT incident_id -> binds INC-3403!
    reset_session()
    env_mt, audit_mt = _setup_task(tmp_path / "mt", "S01")
    mt_mock = ScriptedMockLLM(
        [
            ModelTurn(
                text="",
                function_calls=[
                    ModelFunctionCall(
                        "open_incident",
                        {
                            "title": "Checkout p95 latency high",
                            "severity": 2,
                            "service": "checkout",
                            "summary": "payments dep-4471",
                            "alert_id": "ALT-7811",
                        },
                    )
                ],
            ),
            ModelTurn(text="Opened INC-3403."),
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
            ModelTurn(text="Requested approval for dep-4471."),
        ]
    )
    await respond_async_with_metadata("sess-s01-mt", "E1071", "Investigate ALT-7811.", llm=mt_mock, source_env=env_mt, traces_dir=tmp_path / "traces")
    await respond_async_with_metadata("sess-s01-mt", "E1071", "Request approval to roll back dep-4471.", llm=mt_mock, source_env=env_mt, traces_dir=tmp_path / "traces")
    mt_rows = [json.loads(l) for l in audit_mt.read_text(encoding="utf-8").splitlines() if l.strip()]
    mt_apr = next(r for r in mt_rows if r["function"] == "request_approval" and r["ok"])
    assert mt_apr["args"]["incident_id"] == "INC-3403"

    # 3. Unrelated service MUST NOT inherit INC-3403 (search is NOT in checkout's depends_on closure).
    from agent.core import _SessionState, _resolve_unambiguous_incident_id_async
    from agent.mcp_client import DiscoveredTool, ToolCallOutcome

    class _FakeSvcClient:
        tools = [DiscoveredTool("list_services", "", {}, False)]

        async def call_tool(self, name, args, *, user_id):
            return ToolCallOutcome(
                name, args, True,
                {"services": [
                    {"service": "checkout", "environment": "production", "depends_on": ["cart", "payments"]},
                    {"service": "payments", "environment": "production", "depends_on": []},
                    {"service": "search", "environment": "production", "depends_on": ["catalogue"]},
                ]},
                None, 1.0,
            )

    st_single = _SessionState()
    st_single.update_incidents({"INC-3403": {"incident_id": "INC-3403", "service": "checkout", "environment": "production", "status": "open"}}, turn_index=1)
    assert await _resolve_unambiguous_incident_id_async(
        _FakeSvcClient(), tool_args={"action": "scale", "service": "search", "environment": "production"},
        resolved_target=None, tool_trace=[], state=st_single, user_id="E1071",
    ) is None

    # 4. Ambiguous multiple open production incidents MUST NOT auto-bind either one.
    st_ambig = _SessionState()
    st_ambig.update_incidents(
        {
            "INC-3403": {"incident_id": "INC-3403", "service": "checkout", "environment": "production", "status": "open"},
            "INC-3499": {"incident_id": "INC-3499", "service": "payments", "environment": "production", "status": "open"},
        },
        turn_index=1,
    )
    assert await _resolve_unambiguous_incident_id_async(
        _FakeSvcClient(), tool_args={"action": "restart", "service": "payments", "environment": "production"},
        resolved_target=None, tool_trace=[], state=st_ambig, user_id="E1071",
    ) is None
