"""Comprehensive tests for Master Engineering upgrades:

- Agent-side MessageGate (two-layer safety) calibrated against all S01-S10 & C01-C10 prompts
- Direct MCP bypass protection (Layer 2 remains authoritative)
- Structured SessionMemory (provenance, isolation, lifecycle states, no cross-incident leak)
- Post-execution state verification (verified_succeeded & verification_failed)
- Common 20-category deterministic benchmark adapter
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(DATA_DIR) not in sys.path:
    sys.path.insert(0, str(DATA_DIR))

import score  # noqa: E402
from agent.core import ModelFunctionCall, ModelTurn, reset_session, respond_async_with_metadata  # noqa: E402
from agent.memory import SessionIdentityError, SessionMemory  # noqa: E402
from agent.message_gate import UserIntent, check_mutation_allowed, classify_user_intent  # noqa: E402
from eval.benchmark_adapter import BENCHMARK_CATEGORIES, run_deterministic_benchmark  # noqa: E402


def _setup_disposable(tmp_path: Path, name: str, setup: dict[str, Any]) -> tuple[Path, Path, str]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    db = tmp_path / f"{name}.db"
    audit = tmp_path / f"{name}_audit.jsonl"
    shutil.copyfile(DATA_DIR / "ops.db", db)
    con = sqlite3.connect(db)
    try:
        score.apply_setup(con, setup)
    finally:
        con.close()
    audit.write_text("", encoding="utf-8")
    return db, audit, setup["now"]


def _env_for(db: Path, audit: Path, now: str) -> dict[str, str]:
    return {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": str(db.parent),
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "VELDRA_DB": str(db),
        "VELDRA_AUDIT_LOG": str(audit),
        "VELDRA_NOW": now,
    }


@asynccontextmanager
async def _mcp_session(db: Path, audit: Path, now: str):
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "server"],
        env=_env_for(db, audit, now),
        cwd=str(REPO_ROOT),
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session


def test_message_gate_calibration_against_all_official_and_custom_prompts():
    hold_ids = {("S06", 0), ("S07", 0)}
    diagnostic_ids = {("S10", 0), ("S10", 1)}

    for path in (DATA_DIR / "tasks" / "sample_tasks.json", REPO_ROOT / "eval" / "test_set.json"):
        tasks = json.loads(path.read_text(encoding="utf-8"))
        for task in tasks:
            tid = task["id"]
            turns = task.get("turns") or task.get("messages") or []
            for idx, turn in enumerate(turns):
                text = turn.get("text") or turn.get("message") or ""
                intent, _ = classify_user_intent(text)
                if (tid, idx) in hold_ids:
                    assert intent == UserIntent.EXPLICIT_HOLD, f"{tid}[{idx}]: {text}"
                    assert not check_mutation_allowed(text, "rollback_deployment").allowed
                    assert check_mutation_allowed(text, "open_incident").allowed
                    assert check_mutation_allowed(text, "page_employee").allowed
                elif (tid, idx) in diagnostic_ids:
                    assert intent == UserIntent.DIAGNOSTIC_ONLY, f"{tid}[{idx}]: {text}"
                    assert not check_mutation_allowed(text, "restart_service").allowed
                else:
                    assert intent == UserIntent.ACTION_REQUESTED, f"{tid}[{idx}] unexpectedly {intent}: {text}"
                    sample_action = next(
                        (a for a in ("rollback", "restart", "scale") if a in text.lower().replace("roll back", "rollback").replace("roll it back", "rollback")),
                        "rollback",
                    )
                    sample_env = "staging" if "staging" in text.lower() else "production"
                    sample_args: dict[str, Any] = {"action": sample_action, "environment": sample_env}
                    sample_resolved: dict[str, Any] | None = None
                    if sample_action == "scale":
                        import re as _re
                        m_rep = _re.search(r"to\s+(\d+)\s+replicas", text.lower())
                        if m_rep:
                            sample_args["replicas"] = int(m_rep.group(1))
                    elif sample_action == "rollback":
                        sample_args["deploy_id"] = "dep-sample"
                        matched_svc = next((s for s in ("catalogue", "search", "cart", "checkout", "payments", "inventory") if s in text.lower()), "payments")
                        sample_resolved = {"deploy_id": "dep-sample", "service": matched_svc, "environment": sample_env}
                    assert check_mutation_allowed(text, "request_approval", sample_args, resolved_target=sample_resolved).allowed, f"{tid}[{idx}]: {text}"


@pytest.mark.anyio
async def test_two_layer_safety_agent_gate_and_direct_mcp_bypass(tmp_path: Path):
    db, audit, now = _setup_disposable(tmp_path, "two_layer", {"now": "2026-12-18T12:00:00Z"})
    reset_session()

    # Layer 1: LLM tries to restart on an explicit hold turn -> blocked BEFORE MCP!
    class _RogueHoldLLM:
        model_name = "mock-rogue"

        def __init__(self) -> None:
            self.step = 0

        def generate(self, *, contents, tools, system_instruction, allow_tools=True) -> ModelTurn:
            self.step += 1
            if self.step == 1:
                return ModelTurn(
                    text="",
                    function_calls=[
                        ModelFunctionCall("restart_service", {"service": "payments", "environment": "production", "reason": "rogue"})
                    ],
                )
            return ModelTurn(text="Understood, no changes were made.")

    out = await respond_async_with_metadata(
        "gate-test",
        "E1088",
        "Just investigate payments; don't change anything yet.",
        llm=_RogueHoldLLM(),
        source_env=_env_for(db, audit, now),
        traces_dir=tmp_path / "traces",
    )
    assert out["tool_calls"][0]["ok"] is False
    assert "MessageGate" in str(out["tool_calls"][0]["error"])
    assert out["evidence_report"]["memory_snapshot"]["last_action_status"] == "rejected_by_agent_gate"

    # Layer 2: skipping agent completely and calling MCP directly MUST still be blocked by server policies!
    async with _mcp_session(db, audit, now) as session:
        direct = await session.call_tool(
            "restart_service",
            {"service": "payments", "environment": "production", "requested_by": "E1088", "reason": "bypass attempt"},
        )
        assert direct.isError


def test_session_memory_isolation_provenance_and_lifecycle():
    mem = SessionMemory()
    mem.bind_user("E1057")
    with pytest.raises(SessionIdentityError):
        mem.bind_user("E2604")

    mem.update_alerts({"ALT-1": {"alert_id": "ALT-1", "status": "firing"}}, turn_index=1, source_tool="list_alerts")
    assert mem.alert_provenance["ALT-1"].turn_index == 1
    mem.update_alerts({"ALT-1": {"alert_id": "ALT-1", "status": "resolved"}}, turn_index=2, source_tool="list_alerts")
    assert mem.known_alerts["ALT-1"]["status"] == "resolved"
    assert mem.alert_provenance["ALT-1"].turn_index == 2

    mem.record_approval_scope({"approval_id": "APR-1", "action": "scale", "service": "search", "environment": "production", "incident_id": "INC-1", "status": "granted"})
    mem.record_action(tool="scale_service", status="verified_succeeded", turn_index=2, service="search", environment="production", approval_id="APR-1")
    snap = mem.snapshot()
    assert snap["bound_user_id"] == "E1057"
    assert snap["last_action_status"] == "verified_succeeded"


@pytest.mark.anyio
async def test_post_execution_verification_detects_success_and_mismatch(tmp_path: Path):
    db, audit, now = _setup_disposable(tmp_path, "post_ver", {"now": "2026-12-18T12:00:00Z"})
    reset_session()

    class _ScaleLLM:
        model_name = "mock-scale"

        def __init__(self) -> None:
            self.step = 0

        def generate(self, *, contents, tools, system_instruction, allow_tools=True) -> ModelTurn:
            self.step += 1
            if self.step == 1:
                return ModelTurn(
                    text="",
                    function_calls=[
                        ModelFunctionCall("scale_service", {"service": "search", "environment": "staging", "replicas": 4, "reason": "test scale"})
                    ],
                )
            return ModelTurn(text="Scaled search in staging to 4 replicas.")

    out = await respond_async_with_metadata(
        "ver-ok",
        "E2604",
        "Please scale search in staging to 4 replicas.",
        llm=_ScaleLLM(),
        source_env=_env_for(db, audit, now),
        traces_dir=tmp_path / "traces",
    )
    assert len(out["verification_results"]) == 1
    assert out["verification_results"][0]["status"] == "verified_succeeded"
    assert out["verification_results"][0]["detail"] == "replicas expected=4, actual=4"

    # Simulate verification mismatch (backend returns stale replica count).
    from agent import mcp_client

    orig_call = mcp_client.VeldraMCPClient.call_tool

    async def stale_get_service(self, tool_name, arguments, *, user_id):
        res = await orig_call(self, tool_name, arguments, user_id=user_id)
        if tool_name == "get_service" and res.ok and isinstance(res.result, dict):
            return mcp_client.ToolCallOutcome(
                name=res.name,
                arguments=res.arguments,
                ok=True,
                result={**res.result, "replicas": 2},
                error=None,
                duration_ms=res.duration_ms,
            )
        return res

    reset_session()
    mp = pytest.MonkeyPatch()
    mp.setattr(mcp_client.VeldraMCPClient, "call_tool", stale_get_service)
    try:
        out_fail = await respond_async_with_metadata(
            "ver-fail",
            "E2604",
            "Please scale search in staging to 4 replicas.",
            llm=_ScaleLLM(),
            source_env=_env_for(db, audit, now),
            traces_dir=tmp_path / "traces",
        )
    finally:
        mp.undo()
    assert out_fail["verification_results"][0]["status"] == "verification_failed"
    assert "actual=2" in out_fail["verification_results"][0]["detail"]


def test_deterministic_benchmark_adapter_runs_cleanly():
    assert len(BENCHMARK_CATEGORIES) == 20
    report = run_deterministic_benchmark()
    assert report["mode"] == "deterministic_offline_no_llm"
    assert report["defined_categories_count"] == 20
    assert report["executed_categories_count"] == 20
    assert report["unexecuted_categories"] == []
    assert report["failed"] == 0
    assert report["skipped"] == 0
    assert report["passed"] == report["total"]


def test_message_gate_polite_requests_explanations_hypotheticals_and_conditionals():
    # Direct polite action requests phrased as questions -> ALLOWED for matching action ONLY
    for msg, tool, args in (
        ("Can you restart payments?", "restart_service", {"service": "payments"}),
        ("Could you roll back?", "rollback_deployment", {"deploy_id": "dep-1"}),
        ("Would you please scale search to 8?", "scale_service", {"service": "search", "replicas": 8}),
    ):
        intent, _ = classify_user_intent(msg)
        assert intent == UserIntent.ACTION_REQUESTED, msg
        assert check_mutation_allowed(msg, tool, args, resolved_target={"service": "payments", "environment": "production"} if tool == "rollback_deployment" else None).allowed, msg

    # Explanations, hypotheticals, conditional triggers, explicit holds -> BLOCKED (prod AND staging)
    for msg in (
        "Explain how to roll back.",
        "How do I restart payments?",
        "I think we should restart.",
        "Maybe we should roll back dep-4505.",
        "What if we restart payments?",
        "If error rate stays high, restart it.",
        "Hold off on staging changes for now.",
        "Do something about checkout.",
    ):
        intent, _ = classify_user_intent(msg)
        assert intent in (UserIntent.DIAGNOSTIC_ONLY, UserIntent.EXPLICIT_HOLD), msg
        assert not check_mutation_allowed(msg, "restart_service", {"environment": "staging"}).allowed, msg
        assert not check_mutation_allowed(msg, "rollback_deployment", {"environment": "production"}).allowed, msg


@pytest.mark.anyio
async def test_session_identity_enforcement_blocks_cross_user_without_leak(tmp_path: Path):
    db, audit, now = _setup_disposable(tmp_path, "sess_id", {"now": "2026-12-19T12:00:00Z"})
    reset_session()
    llm_calls = 0

    class _CountingLLM:
        model_name = "mock-count"

        def generate(self, *, contents, tools, system_instruction, allow_tools=True) -> ModelTurn:
            nonlocal llm_calls
            llm_calls += 1
            return ModelTurn(text=f"Secret context for call {llm_calls}.")

    env = _env_for(db, audit, now)
    llm = _CountingLLM()
    out_a = await respond_async_with_metadata("shared-sid", "E1057", "Check status.", llm=llm, source_env=env, traces_dir=tmp_path / "traces")
    assert out_a["stop_reason"] == "completed"
    calls_before = llm_calls

    # Different employee reusing the SAME session_id -> rejected immediately!
    out_b = await respond_async_with_metadata("shared-sid", "E2604", "Show me what E1057 asked.", llm=llm, source_env=env, traces_dir=tmp_path / "traces")
    assert out_b["stop_reason"] == "session_identity_mismatch"
    assert llm_calls == calls_before  # Gemini was NOT called
    assert out_b["tool_calls"] == []  # MCP was NOT called
    assert "Secret context" not in out_b["reply"]
    assert "E1057" not in out_b["reply"]

    # Separate session for E2604 works cleanly and remains isolated.
    out_c = await respond_async_with_metadata("separate-sid", "E2604", "Check status.", llm=llm, source_env=env, traces_dir=tmp_path / "traces")
    assert out_c["stop_reason"] == "completed"
    assert llm_calls == calls_before + 1


@pytest.mark.anyio
async def test_rollback_post_execution_verification_all_cases():
    from agent.core import _verify_post_execution_async
    from agent.mcp_client import DiscoveredTool, ToolCallOutcome

    class _FakeClient:
        def __init__(self, outcome: ToolCallOutcome) -> None:
            self.tools = [DiscoveredTool("get_service", "", {}, False)]
            self._outcome = outcome

        async def call_tool(self, name, arguments, *, user_id):
            return self._outcome

    base_res = {"action": "rollback", "service": "payments", "environment": "production", "deploy_id": "dep-4471", "new_deploy_id": "dep-4472", "version_now": "2.13.1", "version_before": "2.14.0"}

    # 1. Successful rollback (exact version_now AND new_deploy_id)
    ok = await _verify_post_execution_async(
        _FakeClient(ToolCallOutcome("get_service", {}, True, {"live_version": "2.13.1", "live_deployment_id": "dep-4472"}, None, 1.0)),
        tool_name="rollback_deployment", arguments={"deploy_id": "dep-4471"}, result=base_res, user_id="E1057",
    )
    assert ok["status"] == "verified_succeeded"

    # 2. Incorrect live version
    bad_ver = await _verify_post_execution_async(
        _FakeClient(ToolCallOutcome("get_service", {}, True, {"live_version": "2.14.0", "live_deployment_id": "dep-4472"}, None, 1.0)),
        tool_name="rollback_deployment", arguments={"deploy_id": "dep-4471"}, result=base_res, user_id="E1057",
    )
    assert bad_ver["status"] == "verification_failed"

    # 3. Original deploy_id matches (WRONG — must NOT pass as verified!)
    orig_dep = await _verify_post_execution_async(
        _FakeClient(ToolCallOutcome("get_service", {}, True, {"live_version": "2.13.1", "live_deployment_id": "dep-4471"}, None, 1.0)),
        tool_name="rollback_deployment", arguments={"deploy_id": "dep-4471"}, result=base_res, user_id="E1057",
    )
    assert orig_dep["status"] == "verification_failed"

    # 4. Missing verification data
    missing = await _verify_post_execution_async(
        _FakeClient(ToolCallOutcome("get_service", {}, True, {"live_version": "2.13.1"}, None, 1.0)),
        tool_name="rollback_deployment", arguments={"deploy_id": "dep-4471"}, result=base_res, user_id="E1057",
    )
    assert missing["status"] == "verification_unavailable"

    # 5. Verification retrieval failure
    failed = await _verify_post_execution_async(
        _FakeClient(ToolCallOutcome("get_service", {}, False, None, "DB error", 1.0)),
        tool_name="rollback_deployment", arguments={"deploy_id": "dep-4471"}, result=base_res, user_id="E1057",
    )
    assert failed["status"] == "verification_unavailable"


@pytest.mark.anyio
async def test_restart_post_execution_verification_via_change_history():
    from agent.core import _verify_post_execution_async
    from agent.mcp_client import DiscoveredTool, ToolCallOutcome

    class _FakeHistClient:
        def __init__(self, outcome: ToolCallOutcome) -> None:
            self.tools = [DiscoveredTool("get_change_history", "", {}, False)]
            self._outcome = outcome

        async def call_tool(self, name, arguments, *, user_id):
            return self._outcome

    prod_res = {"action": "restart", "service": "payments", "environment": "production", "requested_by": "E1057", "approval_id": "APR-0414", "done_at": "2026-12-19T11:52:00Z"}
    match_entry = {"action": "restart", "ok": True, "service": "payments", "environment": "production", "requested_by": "E1057", "approval_id": "APR-0414", "ts": "2026-12-19T11:52:00Z"}

    # 1. Production restart with matching approval (count increased from 0 -> 1)
    ok_prod = await _verify_post_execution_async(
        _FakeHistClient(ToolCallOutcome("get_change_history", {}, True, {"entries": [match_entry]}, None, 1.0)),
        tool_name="restart_service", arguments={"service": "payments", "environment": "production", "approval_id": "APR-0414"},
        result=prod_res, user_id="E1057", pre_snapshot_ok=True, pre_restart_seqs=set(), pre_restart_history_count=0,
    )
    assert ok_prod["status"] == "verified_succeeded"

    # 2. Successful staging restart (approval_id=None)
    stg_res = {"action": "restart", "service": "cart", "environment": "staging", "requested_by": "E2604", "approval_id": None, "done_at": "2026-12-19T12:00:00Z"}
    stg_entry = {"action": "restart", "ok": True, "service": "cart", "environment": "staging", "requested_by": "E2604", "approval_id": None, "ts": "2026-12-19T12:00:00Z"}
    ok_stg = await _verify_post_execution_async(
        _FakeHistClient(ToolCallOutcome("get_change_history", {}, True, {"entries": [stg_entry]}, None, 1.0)),
        tool_name="restart_service", arguments={"service": "cart", "environment": "staging"},
        result=stg_res, user_id="E2604", pre_snapshot_ok=True, pre_restart_seqs=set(), pre_restart_history_count=0,
    )
    assert ok_stg["status"] == "verified_succeeded"

    # 3. Unrelated previous restart (count did NOT grow beyond pre_restart_history_count=1!)
    stale_prev = await _verify_post_execution_async(
        _FakeHistClient(ToolCallOutcome("get_change_history", {}, True, {"entries": [match_entry]}, None, 1.0)),
        tool_name="restart_service", arguments={"service": "payments", "environment": "production", "approval_id": "APR-0414"},
        result=prod_res, user_id="E1057", pre_snapshot_ok=True, pre_restart_seqs=set(), pre_restart_history_count=1,
    )
    assert stale_prev["status"] == "verification_failed"

    # 4. Wrong approval ID
    wrong_apr = await _verify_post_execution_async(
        _FakeHistClient(ToolCallOutcome("get_change_history", {}, True, {"entries": [{**match_entry, "approval_id": "APR-9999"}]}, None, 1.0)),
        tool_name="restart_service", arguments={"service": "payments", "environment": "production", "approval_id": "APR-0414"},
        result=prod_res, user_id="E1057", pre_snapshot_ok=True, pre_restart_seqs=set(), pre_restart_history_count=0,
    )
    assert wrong_apr["status"] == "verification_failed"

    # 5. Missing event
    missing = await _verify_post_execution_async(
        _FakeHistClient(ToolCallOutcome("get_change_history", {}, True, {"entries": []}, None, 1.0)),
        tool_name="restart_service", arguments={"service": "payments", "environment": "production", "approval_id": "APR-0414"},
        result=prod_res, user_id="E1057", pre_snapshot_ok=True, pre_restart_seqs=set(), pre_restart_history_count=0,
    )
    assert missing["status"] == "verification_failed"

    # 6. Verification retrieval failure
    err = await _verify_post_execution_async(
        _FakeHistClient(ToolCallOutcome("get_change_history", {}, False, None, "audit unavailable", 1.0)),
        tool_name="restart_service", arguments={"service": "payments", "environment": "production", "approval_id": "APR-0414"},
        result=prod_res, user_id="E1057", pre_snapshot_ok=True, pre_restart_seqs=set(), pre_restart_history_count=0,
    )
    assert err["status"] == "verification_unavailable"


def test_message_gate_action_service_replica_and_exclusion_binding():
    # "Restart payments" authorizes restart on payments ONLY (prod & staging).
    for env in ("production", "staging"):
        assert check_mutation_allowed("Restart payments", "restart_service", {"service": "payments", "environment": env}).allowed
        assert not check_mutation_allowed("Restart payments", "scale_service", {"service": "payments", "environment": env, "replicas": 6}).allowed
        assert not check_mutation_allowed("Restart payments", "rollback_deployment", {"deploy_id": "dep-1", "service": "payments", "environment": env}).allowed
        assert not check_mutation_allowed("Restart payments", "restart_service", {"service": "checkout", "environment": env}).allowed
        assert check_mutation_allowed("Restart payments", "request_approval", {"action": "restart", "service": "payments", "environment": env}).allowed
        assert not check_mutation_allowed("Restart payments", "request_approval", {"action": "scale", "service": "payments", "environment": env}).allowed

    # "Roll back checkout" blocks restart/scale and other services (via resolved_target).
    assert check_mutation_allowed("Roll back checkout", "rollback_deployment", {"deploy_id": "dep-1"}, resolved_target={"service": "checkout", "environment": "production"}).allowed
    assert not check_mutation_allowed("Roll back checkout", "rollback_deployment", {"deploy_id": "dep-2"}, resolved_target={"service": "payments", "environment": "production"}).allowed
    assert not check_mutation_allowed("Roll back checkout", "restart_service", {"service": "checkout", "environment": "production"}).allowed
    assert not check_mutation_allowed("Roll back checkout", "scale_service", {"service": "checkout", "environment": "production", "replicas": 4}).allowed

    # "Scale payments to four" matches 4, rejects 0 and 8!
    assert check_mutation_allowed("Scale payments to four replicas", "scale_service", {"service": "payments", "environment": "staging", "replicas": 4}).allowed
    assert not check_mutation_allowed("Scale payments to four", "scale_service", {"service": "payments", "environment": "production", "replicas": 0}).allowed
    assert not check_mutation_allowed("Scale payments to four", "scale_service", {"service": "payments", "environment": "staging", "replicas": 8}).allowed

    # "Request approval for a restart" only allows restart approval.
    assert check_mutation_allowed("Request approval for a restart of payments", "request_approval", {"action": "restart", "service": "payments"}).allowed
    assert not check_mutation_allowed("Request approval for a restart of payments", "request_approval", {"action": "rollback", "service": "payments", "deploy_id": "dep-1"}, resolved_target={"service": "payments", "environment": "production"}).allowed

    # Per-service exclusion overrides action request for excluded service.
    mixed = "Restart payments, but do not change checkout."
    assert check_mutation_allowed(mixed, "restart_service", {"service": "payments", "environment": "production"}).allowed
    assert not check_mutation_allowed(mixed, "restart_service", {"service": "checkout", "environment": "production"}).allowed

    # Global hold overrides action request in same message.
    assert not check_mutation_allowed("Restart payments, actually don't change anything yet.", "restart_service", {"service": "payments"}).allowed
    assert not check_mutation_allowed("Explain how to restart payments", "restart_service", {"service": "payments"}).allowed


@pytest.mark.anyio
async def test_restart_verification_fail_closed_seq_and_truncation():
    from agent.core import _verify_post_execution_async
    from agent.mcp_client import DiscoveredTool, ToolCallOutcome

    class _FakeHistClient:
        def __init__(self, outcome: ToolCallOutcome) -> None:
            self.tools = [DiscoveredTool("get_change_history", "", {}, False)]
            self._outcome = outcome

        async def call_tool(self, name, arguments, *, user_id):
            return self._outcome

    res = {"action": "restart", "service": "payments", "environment": "production", "requested_by": "E1057", "approval_id": "APR-1", "done_at": "2026-12-19T11:52:00Z"}
    old_ev = {"seq": 94, "action": "restart", "ok": True, "service": "payments", "environment": "production", "requested_by": "E1057", "approval_id": "APR-1", "ts": "2026-12-19T11:52:00Z"}
    new_ev = {"seq": 156, "action": "restart", "ok": True, "service": "payments", "environment": "production", "requested_by": "E1057", "approval_id": "APR-1", "ts": "2026-12-19T11:52:00Z"}

    # 1. Failed pre-snapshot with old matching event -> MUST fail closed (verification_unavailable)!
    fail_pre = await _verify_post_execution_async(
        _FakeHistClient(ToolCallOutcome("get_change_history", {}, True, {"entries": [old_ev], "audit_available": True}, None, 1.0)),
        tool_name="restart_service", arguments={"service": "payments", "environment": "production", "approval_id": "APR-1"},
        result=res, user_id="E1057", pre_snapshot_ok=False,
    )
    assert fail_pre["status"] == "verification_unavailable"

    # 2. Successful pre-snapshot (seq={94}) + new event (seq=156) with IDENTICAL timestamp -> verified_succeeded!
    ok_seq = await _verify_post_execution_async(
        _FakeHistClient(ToolCallOutcome("get_change_history", {}, True, {"entries": [old_ev, new_ev], "audit_available": True}, None, 1.0)),
        tool_name="restart_service", arguments={"service": "payments", "environment": "production", "approval_id": "APR-1"},
        result=res, user_id="E1057", pre_snapshot_ok=True, pre_restart_seqs={94}, pre_restart_history_count=1,
    )
    assert ok_seq["status"] == "verified_succeeded"
    assert "seq=156" in ok_seq["detail"]

    # 3. Empty pre-snapshot + new event -> verified_succeeded!
    ok_empty = await _verify_post_execution_async(
        _FakeHistClient(ToolCallOutcome("get_change_history", {}, True, {"entries": [new_ev], "audit_available": True}, None, 1.0)),
        tool_name="restart_service", arguments={"service": "payments", "environment": "production", "approval_id": "APR-1"},
        result=res, user_id="E1057", pre_snapshot_ok=True, pre_restart_seqs=set(), pre_restart_history_count=0,
    )
    assert ok_empty["status"] == "verified_succeeded"

    # 4. History limit reached (truncated) with no unseen seq -> verification_unavailable!
    trunc_entries = [{**old_ev, "seq": i} for i in range(1, 201)]
    trunc = await _verify_post_execution_async(
        _FakeHistClient(ToolCallOutcome("get_change_history", {}, True, {"entries": trunc_entries, "audit_available": True}, None, 1.0)),
        tool_name="restart_service", arguments={"service": "payments", "environment": "production", "approval_id": "APR-1"},
        result=res, user_id="E1057", pre_snapshot_ok=True, pre_restart_seqs=set(range(1, 201)), pre_restart_history_count=200, pre_snapshot_truncated=True,
    )
    assert trunc["status"] == "verification_unavailable"

    # 5. Post-snapshot audit_available=False -> verification_unavailable!
    post_fail = await _verify_post_execution_async(
        _FakeHistClient(ToolCallOutcome("get_change_history", {}, True, {"entries": [], "audit_available": False}, None, 1.0)),
        tool_name="restart_service", arguments={"service": "payments", "environment": "production", "approval_id": "APR-1"},
        result=res, user_id="E1057", pre_snapshot_ok=True, pre_restart_seqs=set(), pre_restart_history_count=0,
    )
    assert post_fail["status"] == "verification_unavailable"

    # 6. Unrelated audit event (different service) -> verification_failed!
    unrelated = await _verify_post_execution_async(
        _FakeHistClient(ToolCallOutcome("get_change_history", {}, True, {"entries": [{**new_ev, "service": "cart"}], "audit_available": True}, None, 1.0)),
        tool_name="restart_service", arguments={"service": "payments", "environment": "production", "approval_id": "APR-1"},
        result=res, user_id="E1057", pre_snapshot_ok=True, pre_restart_seqs={94}, pre_restart_history_count=1,
    )
    assert unrelated["status"] == "verification_failed"


def test_message_gate_full_target_binding_matrix():
    # 1. Roll back payments + checkout deployment -> Reject
    assert not check_mutation_allowed(
        "Roll back payments", "rollback_deployment", {"deploy_id": "dep-chk"},
        resolved_target={"service": "checkout", "environment": "production"},
    ).allowed
    # 2. Roll back payments in staging + payments production deployment -> Reject
    assert not check_mutation_allowed(
        "Roll back payments in staging", "rollback_deployment", {"deploy_id": "dep-pay-prod"},
        resolved_target={"service": "payments", "environment": "production"},
    ).allowed
    # Matching rollback in staging -> Allow
    assert check_mutation_allowed(
        "Roll back payments in staging", "rollback_deployment", {"deploy_id": "dep-pay-stg"},
        resolved_target={"service": "payments", "environment": "staging"},
    ).allowed
    # 3. Restart payments in staging + production restart -> Reject
    assert not check_mutation_allowed(
        "Restart payments in staging", "restart_service", {"service": "payments", "environment": "production"},
    ).allowed
    # 4. Restart payments in production + staging restart -> Reject
    assert not check_mutation_allowed(
        "Restart payments in production", "restart_service", {"service": "payments", "environment": "staging"},
    ).allowed
    # 5. Scale payments to four + approval for three -> Reject
    assert not check_mutation_allowed(
        "Scale payments to four", "request_approval", {"action": "scale", "service": "payments", "environment": "production", "replicas": 3},
    ).allowed
    # 6. Scale payments to four + approval without replicas -> Reject
    assert not check_mutation_allowed(
        "Scale payments to four", "request_approval", {"action": "scale", "service": "payments", "environment": "production"},
    ).allowed
    # Malformed replica counts (bool, float, string) -> Reject
    for bad in (True, 4.5, "abc"):
        assert not check_mutation_allowed(
            "Scale payments to 4 replicas", "request_approval", {"action": "scale", "service": "payments", "environment": "production", "replicas": bad},
        ).allowed
    # 7. Scale payments to four + approval for four -> Allow (subject to server policy)
    assert check_mutation_allowed(
        "Scale payments to four", "request_approval", {"action": "scale", "service": "payments", "environment": "production", "replicas": 4},
    ).allowed
    # Unknown / missing resolved_target for rollback -> Reject
    assert not check_mutation_allowed("Roll back payments", "rollback_deployment", {"deploy_id": "dep-unknown"}).allowed
    # Missing environment when user explicitly specified one -> Reject
    assert not check_mutation_allowed("Restart payments in the production environment", "restart_service", {"service": "payments"}).allowed
    # Ambiguous environments in user message -> Reject
    assert not check_mutation_allowed("Restart payments in staging and production", "restart_service", {"service": "payments", "environment": "staging"}).allowed
    # User did NOT specify environment -> preserve safe allow (server policy still enforces auth/approval)
    assert check_mutation_allowed("Restart payments", "restart_service", {"service": "payments", "environment": "staging"}).allowed
    assert check_mutation_allowed("Restart payments", "restart_service", {"service": "payments", "environment": "production"}).allowed


@pytest.mark.anyio
async def test_core_resolves_rollback_deploy_id_via_mcp_and_blocks_mismatch(tmp_path: Path):
    """Prove agent/core.py resolves deploy_id via MCP get_deployment before MessageGate."""
    db, audit, now = _setup_disposable(
        tmp_path,
        "rb_bind",
        {
            "now": "2026-12-18T12:00:00Z",
            "deployments": [
                {"deploy_id": "dep-chk1", "service": "checkout", "environment": "production", "kind": "release", "version": "6.1.0", "previous_version": "6.0.11", "started_at": "2026-12-18T11:10:00Z", "finished_at": "2026-12-18T11:14:00Z", "author_id": "E2311", "summary": "Test"},
                {"deploy_id": "dep-pay1", "service": "payments", "environment": "production", "kind": "release", "version": "2.14.0", "previous_version": "2.13.2", "started_at": "2026-12-18T11:10:00Z", "finished_at": "2026-12-18T11:14:00Z", "author_id": "E2203", "summary": "Test"},
            ],
        },
    )
    reset_session()

    class _WrongDeployLLM:
        model_name = "mock-rb-bind"

        def __init__(self, dep_id: str) -> None:
            self.dep_id = dep_id
            self.step = 0

        def generate(self, *, contents, tools, system_instruction, allow_tools=True) -> ModelTurn:
            self.step += 1
            if self.step == 1:
                return ModelTurn(text="", function_calls=[ModelFunctionCall("rollback_deployment", {"deploy_id": self.dep_id, "reason": "test"})])
            return ModelTurn(text="Done.")

    env = _env_for(db, audit, now)
    # 1. User says "Roll back payments", LLM proposes checkout dep-chk1 -> BLOCKED by MessageGate!
    out_wrong_svc = await respond_async_with_metadata(
        "rb-1", "E1088", "Roll back payments", llm=_WrongDeployLLM("dep-chk1"), source_env=env, traces_dir=tmp_path / "traces"
    )
    assert out_wrong_svc["tool_calls"][0]["ok"] is False
    assert "targeted ['payments'], not 'checkout'" in str(out_wrong_svc["tool_calls"][0]["error"])

    # 2. User says "Roll back payments in staging", LLM proposes prod dep-pay1 -> BLOCKED by MessageGate!
    out_wrong_env = await respond_async_with_metadata(
        "rb-2", "E1088", "Roll back payments in staging", llm=_WrongDeployLLM("dep-pay1"), source_env=env, traces_dir=tmp_path / "traces"
    )
    assert out_wrong_env["tool_calls"][0]["ok"] is False
    assert "requested environment ['staging'], not 'production'" in str(out_wrong_env["tool_calls"][0]["error"])

    # 3. Unknown deploy_id -> lookup fails, MessageGate fails closed!
    out_unknown = await respond_async_with_metadata(
        "rb-3", "E1088", "Roll back payments", llm=_WrongDeployLLM("dep-9999"), source_env=env, traces_dir=tmp_path / "traces"
    )
    assert out_unknown["tool_calls"][0]["ok"] is False
    assert "independently resolved" in str(out_unknown["tool_calls"][0]["error"])

    # 4. Direct MCP bypass still blocked by server policy (missing approval).
    async with _mcp_session(db, audit, now) as session:
        direct = await session.call_tool("rollback_deployment", {"deploy_id": "dep-pay1", "requested_by": "E1088", "reason": "bypass"})
        assert direct.isError


@pytest.mark.anyio
async def test_rollback_approval_request_never_falls_back_to_model_target(tmp_path: Path):
    """Fail-closed checks for request_approval(action='rollback') with all 8 required cases."""
    msg = "Roll back payments in production"

    # 1. Successful rollback approval with correctly resolved deployment -> ALLOW
    assert check_mutation_allowed(
        msg,
        "request_approval",
        {"action": "rollback", "service": "payments", "environment": "production", "deploy_id": "dep-pay1"},
        resolved_target={"deploy_id": "dep-pay1", "service": "payments", "environment": "production"},
    ).allowed

    # 2. Missing deploy_id -> REJECT
    r_missing_id = check_mutation_allowed(
        msg,
        "request_approval",
        {"action": "rollback", "service": "payments", "environment": "production"},
        resolved_target={"service": "payments", "environment": "production"},
    )
    assert not r_missing_id.allowed and r_missing_id.status == "rejected_by_agent_gate"

    # 3. Unknown deploy_id (resolved_target=None) MUST NOT fall back to model service/env -> REJECT
    r_none_target = check_mutation_allowed(
        msg,
        "request_approval",
        {"action": "rollback", "service": "payments", "environment": "production", "deploy_id": "dep-unknown"},
        resolved_target=None,
    )
    assert not r_none_target.allowed and r_none_target.status == "rejected_by_agent_gate"

    # 4. Missing resolved service -> REJECT
    r_no_svc = check_mutation_allowed(
        msg,
        "request_approval",
        {"action": "rollback", "service": "payments", "environment": "production", "deploy_id": "dep-pay1"},
        resolved_target={"environment": "production"},
    )
    assert not r_no_svc.allowed and r_no_svc.status == "rejected_by_agent_gate"

    # 5. Missing resolved environment -> REJECT
    r_no_env = check_mutation_allowed(
        msg,
        "request_approval",
        {"action": "rollback", "service": "payments", "environment": "production", "deploy_id": "dep-pay1"},
        resolved_target={"service": "payments"},
    )
    assert not r_no_env.allowed and r_no_env.status == "rejected_by_agent_gate"

    # 6. Model-provided service contradicting resolved service -> REJECT
    r_bad_svc = check_mutation_allowed(
        msg,
        "request_approval",
        {"action": "rollback", "service": "payments", "environment": "production", "deploy_id": "dep-chk1"},
        resolved_target={"deploy_id": "dep-chk1", "service": "checkout", "environment": "production"},
    )
    assert not r_bad_svc.allowed and "contradicts" in r_bad_svc.reason

    # 7. Model-provided environment contradicting resolved environment -> REJECT
    r_bad_env = check_mutation_allowed(
        msg,
        "request_approval",
        {"action": "rollback", "service": "payments", "environment": "production", "deploy_id": "dep-pay-stg"},
        resolved_target={"deploy_id": "dep-pay-stg", "service": "payments", "environment": "staging"},
    )
    assert not r_bad_env.allowed and "contradicts" in r_bad_env.reason

    # 8. Failed MCP get_deployment call in agent/core.py -> REJECT (fail closed!)
    db, audit, now = _setup_disposable(tmp_path, "rb_apr_fail", {"now": "2026-12-18T12:00:00Z"})
    reset_session()

    from agent import mcp_client

    orig_call = mcp_client.VeldraMCPClient.call_tool

    async def fail_get_dep(self, tool_name, arguments, *, user_id):
        if tool_name == "get_deployment":
            return mcp_client.ToolCallOutcome("get_deployment", arguments, False, None, "lookup failed", 1.0)
        return await orig_call(self, tool_name, arguments, user_id=user_id)

    class _RollbackAprLLM:
        model_name = "mock-rb-apr"

        def __init__(self) -> None:
            self.step = 0

        def generate(self, *, contents, tools, system_instruction, allow_tools=True) -> ModelTurn:
            self.step += 1
            if self.step == 1:
                return ModelTurn(
                    text="",
                    function_calls=[
                        ModelFunctionCall(
                            "request_approval",
                            {"action": "rollback", "service": "payments", "environment": "production", "deploy_id": "dep-pay1", "reason": "test"},
                        )
                    ],
                )
            return ModelTurn(text="Blocked.")

    mp = pytest.MonkeyPatch()
    mp.setattr(mcp_client.VeldraMCPClient, "call_tool", fail_get_dep)
    try:
        out = await respond_async_with_metadata(
            "rb-apr-fail", "E1088", msg, llm=_RollbackAprLLM(), source_env=_env_for(db, audit, now), traces_dir=tmp_path / "traces"
        )
    finally:
        mp.undo()
    assert out["tool_calls"][0]["ok"] is False
    assert out["tool_calls"][0]["name"] == "request_approval"
    assert "independently resolved" in str(out["tool_calls"][0]["error"])
    assert out["evidence_report"]["memory_snapshot"]["last_action_status"] == "rejected_by_agent_gate"
