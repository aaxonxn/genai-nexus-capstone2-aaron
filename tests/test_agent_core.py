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
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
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
