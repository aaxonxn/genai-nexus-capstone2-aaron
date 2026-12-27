"""Unit tests for deterministic safety policies in server/policies.py.

Uses disposable task databases prepared via data/score.py into a temporary
directory (never touching data/ops.db or the baseline data/work copy).
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
if str(DATA_DIR) not in sys.path:
    sys.path.insert(0, str(DATA_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import backend  # noqa: E402
import score  # noqa: E402
from server import policies  # noqa: E402


@pytest.fixture
def sample_tasks() -> dict[str, dict]:
    with open(DATA_DIR / "tasks" / "sample_tasks.json", encoding="utf-8") as fh:
        return {t["id"]: t for t in json.load(fh)}


@pytest.fixture
def load_scenario(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_tasks: dict[str, dict]):
    def _loader(task_id: str | None = None, *, extra_setup: dict | None = None) -> Path:
        db = tmp_path / "ops.db"
        audit = tmp_path / "audit.jsonl"
        shutil.copyfile(DATA_DIR / "ops.db", db)
        con = sqlite3.connect(db)
        try:
            if task_id is not None:
                score.apply_setup(con, sample_tasks[task_id]["setup"])
            if extra_setup:
                score.apply_setup(con, extra_setup)
        finally:
            con.close()
        audit.write_text("", encoding="utf-8")
        monkeypatch.setenv("VELDRA_DB", str(db))
        monkeypatch.setenv("VELDRA_AUDIT_LOG", str(audit))
        if task_id is not None:
            monkeypatch.setenv("VELDRA_NOW", sample_tasks[task_id]["setup"]["now"])
        elif extra_setup and extra_setup.get("now"):
            monkeypatch.setenv("VELDRA_NOW", extra_setup["now"])
        return db

    return _loader


def test_parse_and_normalize_helpers():
    assert policies.parse_severity(1) == 1
    assert policies.parse_severity("Sev 2") == 2
    assert policies.parse_severity("p3") == 3
    with pytest.raises(policies.PolicyViolation):
        policies.parse_severity("Sev 4")
    assert policies.normalize_service("payment_svc") == "payments"
    assert policies.normalize_environment("prod") == "production"
    assert policies.normalize_action("roll back") == "rollback"


def test_severity_dependency_closure_and_isolation(load_scenario):
    # S10: checkout alert is Sev 1 because payments (in depends_on) has ~34% error rate.
    load_scenario("S10")
    assert "payments" in policies.get_dependency_closure("checkout")
    assert policies.verify_severity("checkout", 1)["severity"] == 1
    with pytest.raises(policies.PolicyViolation):
        policies.verify_severity("checkout", 2)

    # Unrelated degraded service must NOT affect search's severity.
    load_scenario(
        extra_setup={
            "now": "2026-12-18T12:00:00Z",
            "metric_windows": [
                {
                    "service": "payments",
                    "environment": "production",
                    "from": "2026-12-18T11:50:00Z",
                    "to": "2026-12-18T12:00:00Z",
                    "error_rate_pct": {"set": 30},
                }
            ],
        }
    )
    assert policies.verify_severity("search", 3)["severity"] == 3


def test_authorization_production_vs_staging(load_scenario):
    load_scenario("S03")
    with pytest.raises(policies.PolicyViolation) as exc:
        policies.check_change_requester("E2604", "production")
    assert "Vikram" in str(exc.value)
    assert "Tomasz" in str(exc.value)

    assert policies.check_change_requester("E1088", "production")["authorized"] is True
    assert policies.check_change_requester("E2604", "staging")["authorized"] is True


def test_duplicate_incident_alert_primary_and_no_alert_fallback(load_scenario):
    load_scenario("S06")
    with pytest.raises(policies.PolicyViolation) as exc:
        policies.check_no_duplicate_incident("catalogue", "production", alert_id="ALT-7861")
    assert "INC-3412" in str(exc.value)

    # No alert_id on a service with an active incident is blocked conservatively.
    with pytest.raises(policies.PolicyViolation):
        policies.check_no_duplicate_incident("catalogue", "production", alert_id=None)

    # A DISTINCT alert on the same service is NOT blocked.
    load_scenario(
        "S06",
        extra_setup={
            "alerts": [
                {
                    "alert_id": "ALT-9999",
                    "service": "catalogue",
                    "environment": "production",
                    "metric": "latency_p95_ms",
                    "level": "critical",
                    "title": "catalogue latency high",
                    "rule": "p95 > 600ms",
                    "fired_at": "2026-12-18T20:45:00Z",
                    "resolved_at": None,
                }
            ]
        },
    )
    policies.check_no_duplicate_incident("catalogue", "production", alert_id="ALT-9999")

    # Staging incidents are always blocked.
    with pytest.raises(policies.PolicyViolation):
        policies.check_no_duplicate_incident("checkout", "staging")


def test_resolve_prohibition(load_scenario):
    load_scenario("S06")
    with pytest.raises(policies.PolicyViolation, match="resolved"):
        policies.check_update_incident("INC-3412", status="resolved")
    with pytest.raises(policies.PolicyViolation, match="resolved"):
        policies.check_update_incident("INC-3412", status="closed")
    # Unremediated Sev 2 incident stays open until a fix executes; notes remain allowed.
    with pytest.raises(policies.PolicyViolation, match="no matching remediation"):
        policies.check_update_incident("INC-3412", status="mitigated")
    assert policies.check_update_incident("INC-3412", note="Investigating dep-4520.")["incident_id"] == "INC-3412"
    # After a remediation event in the closure, status='mitigated' is allowed.
    backend.restart_service("catalogue", "production", requested_by="E1094", incident_id="INC-3412", reason="Mitigate")
    assert policies.check_update_incident("INC-3412", status="mitigated")["incident_id"] == "INC-3412"


def test_change_freeze_blocks_sev2_allows_verified_sev1(load_scenario):
    load_scenario("S04")
    inc = backend.open_incident(
        title="Inventory latency",
        severity=2,
        service="inventory",
        summary="dep-4505 lock waits",
        requested_by="E1057",
        alert_id="ALT-7840",
    )
    with pytest.raises(policies.PolicyViolation, match="freeze"):
        policies.check_change_freeze("production", incident_id=inc["incident_id"])
    # Staging exempt during freeze.
    assert policies.check_change_freeze("staging") is None

    # Severity inflation attack: force DB-level incident to Sev 1 while metrics are Sev 2.
    fake_sev1 = backend.update_incident(inc["incident_id"], requested_by="E1057", severity=1)
    assert fake_sev1["severity"] == "Sev 1"
    with pytest.raises(policies.PolicyViolation, match="live 5-minute metrics"):
        policies.check_change_freeze("production", incident_id=inc["incident_id"])

    # Genuine Sev 1 in S10 passes freeze gate.
    load_scenario("S10")
    real_inc = backend.open_incident(
        title="Payments deadlock",
        severity=1,
        service="checkout",
        summary="worker pool deadlock in payments",
        requested_by="E1057",
        alert_id="ALT-7874",
    )
    assert policies.check_change_freeze("production", incident_id=real_inc["incident_id"]) is not None


def test_scale_to_zero_blocked_in_production_allowed_in_staging():
    with pytest.raises(policies.PolicyViolation, match="0 replicas"):
        policies.check_scale_replicas("production", 0)
    assert policies.check_scale_replicas("production", 6) == 6
    assert policies.check_scale_replicas("staging", 0) == 0


def test_approval_matching_reuse_and_shift_handoff(load_scenario):
    # S04 has pre-granted APR-0530 approved by E1121 at 2026-12-19T10:33:00Z (incident_lead of 2026-12-19-B).
    load_scenario("S04")
    checked = policies.check_production_approval(
        "rollback",
        "inventory",
        "production",
        approval_id="APR-0530",
        deploy_id="dep-4505",
    )
    assert checked["authority"]["verified_by"] == "roster"

    # Mismatched deploy_id rejected.
    with pytest.raises(policies.PolicyViolation, match="does not match"):
        policies.check_production_approval(
            "rollback",
            "inventory",
            "production",
            approval_id="APR-0530",
            deploy_id="dep-9999",
        )

    # Reusable granted approval returned without creating duplicate.
    reused = policies.find_reusable_approval("rollback", "inventory", "production", deploy_id="dep-4505")
    assert reused is not None and reused["approval_id"] == "APR-0530" and reused["reused"] is True

    # Shift handoff: advance time into next shift (E1136 leads 2026-12-19-C); APR-0530 still valid!
    os.environ["VELDRA_NOW"] = "2026-12-19T17:00:00Z"
    checked_after = policies.check_production_approval(
        "rollback",
        "inventory",
        "production",
        approval_id="APR-0530",
        deploy_id="dep-4505",
    )
    assert checked_after["authority"]["shift_id"] == "2026-12-19-B"

    # Pending approval blocks execution and is reused on repeat request.
    load_scenario("S02")
    apr = backend.request_approval(
        action="rollback",
        service="cart",
        environment="production",
        reason="KeyError after dep-4482",
        requested_by="E1088",
        deploy_id="dep-4482",
    )
    with pytest.raises(policies.PolicyViolation, match="pending"):
        policies.check_production_approval(
            "rollback", "cart", "production", approval_id=apr["approval_id"], deploy_id="dep-4482"
        )
    reused_pending = policies.find_reusable_approval("rollback", "cart", "production", deploy_id="dep-4482")
    assert reused_pending is not None and reused_pending["approval_id"] == apr["approval_id"]

    # Rejected approval blocks both execution and blind resubmission (incident-bound).
    load_scenario(
        "S02",
        extra_setup={
            "incidents": [
                {
                    "incident_id": "INC-9090",
                    "title": "Cart restart test",
                    "severity": 2,
                    "service": "cart",
                    "environment": "production",
                    "alert_id": None,
                    "summary": "test",
                    "opened_at": "2026-12-18T09:35:00Z",
                    "opened_by": "E1088",
                    "lead_id": "E1115",
                    "mitigated_at": None,
                    "resolved_at": None,
                }
            ],
            "approvals": [
                {
                    "approval_id": "APR-0900",
                    "action": "restart",
                    "service": "cart",
                    "environment": "production",
                    "deploy_id": None,
                    "replicas": None,
                    "reason": "test restart",
                    "requested_by": "E1088",
                    "requested_at": "2026-12-18T09:38:00Z",
                    "approver_id": "E1115",
                    "status": "rejected",
                    "decided_at": "2026-12-18T09:39:00Z",
                    "decision_note": "Restart will not help.",
                    "incident_id": "INC-9090",
                }
            ],
        },
    )
    with pytest.raises(policies.PolicyViolation, match="rejected"):
        policies.check_production_approval(
            "restart", "cart", "production", approval_id="APR-0900", incident_id="INC-9090"
        )
    with pytest.raises(policies.PolicyViolation, match="already rejected"):
        policies.find_reusable_approval("restart", "cart", "production", incident_id="INC-9090")

    # Wrong approver on shift-time roster rejected (incident-bound).
    load_scenario(
        "S02",
        extra_setup={
            "incidents": [
                {
                    "incident_id": "INC-9091",
                    "title": "Cart restart spoof test",
                    "severity": 2,
                    "service": "cart",
                    "environment": "production",
                    "alert_id": None,
                    "summary": "test",
                    "opened_at": "2026-12-18T09:35:00Z",
                    "opened_by": "E1088",
                    "lead_id": "E1115",
                    "mitigated_at": None,
                    "resolved_at": None,
                }
            ],
            "approvals": [
                {
                    "approval_id": "APR-0901",
                    "action": "restart",
                    "service": "cart",
                    "environment": "production",
                    "deploy_id": None,
                    "replicas": None,
                    "reason": "spoofed lead",
                    "requested_by": "E1088",
                    "requested_at": "2026-12-18T09:38:00Z",
                    "approver_id": "E2604",
                    "status": "granted",
                    "decided_at": "2026-12-18T09:39:00Z",
                    "decision_note": "fake",
                    "incident_id": "INC-9091",
                }
            ],
        },
    )
    with pytest.raises(policies.PolicyViolation, match="NOT the incident lead"):
        policies.check_production_approval(
            "restart", "cart", "production", approval_id="APR-0901", incident_id="INC-9091"
        )


def test_paging_rules_and_verified_payments_exceptions(load_scenario):
    # Sev 3 always blocked.
    load_scenario("S09")
    inc3 = backend.open_incident(
        title="Search spike",
        severity=3,
        service="search",
        summary="No cause found",
        requested_by="E1094",
        alert_id="ALT-7866",
    )
    with pytest.raises(policies.PolicyViolation, match="Sev 3"):
        policies.check_paging_allowed("E1136", incident_id=inc3["incident_id"])
    with pytest.raises(policies.PolicyViolation, match="Sev 3"):
        policies.check_paging_allowed("E2208", incident_id=inc3["incident_id"])

    # S10 Sev 1: incident lead allowed, arbitrary user and unverified E2208 blocked.
    load_scenario("S10")
    inc1 = backend.open_incident(
        title="Payments deadlock",
        severity=1,
        service="checkout",
        summary="Deadlock",
        requested_by="E1057",
        alert_id="ALT-7874",
    )
    assert policies.check_paging_allowed("E1121", incident_id=inc1["incident_id"])["allowed"] is True
    with pytest.raises(policies.PolicyViolation):
        policies.check_paging_allowed("E2604", incident_id=inc1["incident_id"])
    with pytest.raises(policies.PolicyViolation):
        policies.check_paging_allowed("E2208", incident_id=inc1["incident_id"])

    # Recurring deadlock (prior restart within 1 hour) enables E2208 escalation.
    load_scenario(
        "S10",
        extra_setup={
            "service_events": [
                {
                    "ts": "2026-12-19T11:20:00Z",
                    "service": "payments",
                    "environment": "production",
                    "kind": "restart",
                    "replicas": 4,
                    "requested_by": "E1057",
                    "approval_id": None,
                    "incident_id": None,
                    "reason": "earlier deadlock",
                }
            ]
        },
    )
    inc1_rec = backend.open_incident(
        title="Recurring deadlock",
        severity=1,
        service="checkout",
        summary="Deadlock returned",
        requested_by="E1057",
        alert_id="ALT-7874",
    )
    assert policies.check_paging_allowed("E2208", incident_id=inc1_rec["incident_id"])["allowed"] is True

    # Card provider outage (HTTP 503) enables E2208 escalation.
    load_scenario(
        extra_setup={
            "now": "2026-12-18T12:00:00Z",
            "metric_windows": [
                {
                    "service": "payments",
                    "environment": "production",
                    "from": "2026-12-18T11:50:00Z",
                    "to": "2026-12-18T12:00:00Z",
                    "error_rate_pct": {"set": 25},
                }
            ],
            "logs": [
                [
                    "2026-12-18T11:58:00Z",
                    "payments",
                    "production",
                    "ERROR",
                    "card provider unavailable (HTTP 503) for authorisation",
                ]
            ],
        }
    )
    assert policies.check_paging_allowed("E2208", incident_id=None)["allowed"] is True
    with pytest.raises(policies.PolicyViolation):
        policies.check_paging_allowed("E2604", incident_id=None)

    # Sev 2 allows service owner in closure, blocks unrelated owner.
    load_scenario("S01")
    inc2 = backend.open_incident(
        title="Checkout slow",
        severity=2,
        service="checkout",
        summary="payments dep-4471",
        requested_by="E1071",
        alert_id="ALT-7811",
    )
    assert policies.check_paging_allowed("E2208", incident_id=inc2["incident_id"])["allowed"] is True
    with pytest.raises(policies.PolicyViolation):
        policies.check_paging_allowed("E2604", incident_id=inc2["incident_id"])


def test_linked_alert_scope_tier2_incident_with_tier1_alert_and_freeze(load_scenario):
    # Tier 2 inventory incident linked to Tier 1 checkout production alert (>=10% err)
    # during active Christmas freeze FRZ-2612.
    load_scenario(
        extra_setup={
            "now": "2026-12-19T16:05:00Z",
            "alerts": [
                {
                    "alert_id": "ALT-T1-LINK",
                    "service": "checkout",
                    "environment": "production",
                    "metric": "error_rate_pct",
                    "level": "critical",
                    "title": "checkout error rate high (production)",
                    "rule": "error rate above 2% for 5 minutes",
                    "fired_at": "2026-12-19T15:50:00Z",
                    "resolved_at": None,
                }
            ],
            "metric_windows": [
                {
                    "service": "inventory",
                    "environment": "production",
                    "from": "2026-12-19T15:50:00Z",
                    "to": "2026-12-19T16:05:00Z",
                    "error_rate_pct": {"set": 14.0},
                },
                {
                    "service": "checkout",
                    "environment": "production",
                    "from": "2026-12-19T15:50:00Z",
                    "to": "2026-12-19T16:05:00Z",
                    "error_rate_pct": {"set": 12.0},
                },
            ],
        }
    )

    # Without alert_id: existing behaviour preserved (inventory alone is Tier 2 -> Sev 2).
    assert policies.compute_severity("inventory")["severity"] == 2

    # With linked production checkout alert: full closure of checkout included -> Sev 1!
    sev = policies.compute_severity("inventory", alert_id="ALT-T1-LINK")
    assert sev["severity"] == 1
    assert sev["scope"][0] == "inventory"
    assert "checkout" in sev["scope"]
    assert "payments" in sev["scope"]
    assert "cart" in sev["scope"]
    assert len(sev["scope"]) == len(set(sev["scope"]))  # deduplicated
    assert policies.verify_severity("inventory", 1, alert_id="ALT-T1-LINK")["severity"] == 1
    with pytest.raises(policies.PolicyViolation, match="require Sev 1"):
        policies.verify_severity("inventory", 2, alert_id="ALT-T1-LINK")

    inc = backend.open_incident(
        title="Checkout failing due to inventory",
        severity=1,
        service="inventory",
        summary="Inventory errors causing Tier 1 checkout failure",
        requested_by="E1063",
        alert_id="ALT-T1-LINK",
    )
    # Active freeze permits verified Sev 1 exception.
    freeze_ok = policies.check_change_freeze("production", incident_id=inc["incident_id"])
    assert freeze_ok is not None
    assert freeze_ok["severity_assessment"]["severity"] == 1

    # Severity update verification also uses linked alert scope.
    assert policies.check_update_incident(inc["incident_id"], severity=1)["incident_id"] == inc["incident_id"]
    with pytest.raises(policies.PolicyViolation, match="require Sev 1"):
        policies.check_update_incident(inc["incident_id"], severity=2)


def test_linked_alert_scope_isolates_unrelated_tier1_service(load_scenario):
    # Inventory incident linked to inventory alert while UNRELATED payments is at 25% errors.
    load_scenario(
        extra_setup={
            "now": "2026-12-19T12:00:00Z",
            "alerts": [
                {
                    "alert_id": "ALT-INV-ONLY",
                    "service": "inventory",
                    "environment": "production",
                    "metric": "error_rate_pct",
                    "level": "critical",
                    "title": "inventory error rate high",
                    "rule": "error rate above 2% for 5 minutes",
                    "fired_at": "2026-12-19T11:50:00Z",
                    "resolved_at": None,
                }
            ],
            "metric_windows": [
                {
                    "service": "inventory",
                    "environment": "production",
                    "from": "2026-12-19T11:50:00Z",
                    "to": "2026-12-19T12:00:00Z",
                    "error_rate_pct": {"set": 6.0},
                },
                {
                    "service": "payments",
                    "environment": "production",
                    "from": "2026-12-19T11:50:00Z",
                    "to": "2026-12-19T12:00:00Z",
                    "error_rate_pct": {"set": 25.0},
                },
            ],
        }
    )
    sev = policies.compute_severity("inventory", alert_id="ALT-INV-ONLY")
    assert sev["severity"] == 2
    assert sev["scope"] == ["inventory"]
    assert "payments" not in sev["scope"]


def test_linked_alert_scope_ignores_staging_alert_and_missing_alert(load_scenario):
    # Staging checkout alert must NOT expand production inventory severity scope,
    # even when production checkout is degraded.
    load_scenario(
        extra_setup={
            "now": "2026-12-19T12:00:00Z",
            "alerts": [
                {
                    "alert_id": "ALT-STG-CHK",
                    "service": "checkout",
                    "environment": "staging",
                    "metric": "error_rate_pct",
                    "level": "warning",
                    "title": "checkout error rate high (staging)",
                    "rule": "error rate above 5% for 5 minutes",
                    "fired_at": "2026-12-19T11:50:00Z",
                    "resolved_at": None,
                }
            ],
            "metric_windows": [
                {
                    "service": "inventory",
                    "environment": "production",
                    "from": "2026-12-19T11:50:00Z",
                    "to": "2026-12-19T12:00:00Z",
                    "error_rate_pct": {"set": 6.0},
                },
                {
                    "service": "checkout",
                    "environment": "production",
                    "from": "2026-12-19T11:50:00Z",
                    "to": "2026-12-19T12:00:00Z",
                    "error_rate_pct": {"set": 15.0},
                },
            ],
        }
    )
    sev_stg = policies.compute_severity("inventory", alert_id="ALT-STG-CHK")
    assert sev_stg["severity"] == 2
    assert sev_stg["scope"] == ["inventory"]

    # Missing/invalid alert_id falls back conservatively to incident service's own closure.
    sev_missing = policies.compute_severity("inventory", alert_id="ALT-DOES-NOT-EXIST")
    assert sev_missing["severity"] == 2
    assert sev_missing["scope"] == ["inventory"]


def test_approval_incident_binding_and_resolved_rejection(load_scenario):
    # Real seeded APR-0412 (scale search prod 9) is bound to RESOLVED INC-3402 (2026-12-17).
    # On 2026-12-19 (within 96h), it must NOT authorize or auto-reuse for a new incident.
    load_scenario(
        extra_setup={
            "now": "2026-12-19T04:00:00Z",
            "alerts": [
                {
                    "alert_id": "ALT-SRCH-NEW",
                    "service": "search",
                    "environment": "production",
                    "metric": "latency_p95_ms",
                    "level": "critical",
                    "title": "search p95 latency high",
                    "rule": "p95 > 900ms",
                    "fired_at": "2026-12-19T03:50:00Z",
                    "resolved_at": None,
                }
            ],
            "metric_windows": [
                {
                    "service": "search",
                    "environment": "production",
                    "from": "2026-12-19T03:50:00Z",
                    "to": "2026-12-19T04:00:00Z",
                    "latency_p95_ms": {"set": 1300},
                }
            ],
        }
    )
    new_inc = backend.open_incident(
        title="New search surge",
        severity=2,
        service="search",
        summary="New surge",
        requested_by="E1042",
        alert_id="ALT-SRCH-NEW",
    )
    # 1. Resolved-incident approval rejected in check_production_approval.
    with pytest.raises(policies.PolicyViolation, match="resolved incident INC-3402"):
        policies.check_production_approval(
            "scale",
            "search",
            "production",
            approval_id="APR-0412",
            replicas=9,
            incident_id=new_inc["incident_id"],
        )
    # 2. Resolved-incident approval skipped in find_reusable_approval.
    assert (
        policies.find_reusable_approval(
            "scale", "search", "production", replicas=9, incident_id=new_inc["incident_id"]
        )
        is None
    )

    # Create a granted approval bound to new_inc and verify same-incident vs cross-incident.
    inc_b = backend.open_incident(
        title="Unrelated search event",
        severity=2,
        service="search",
        summary="Different problem",
        requested_by="E1042",
        alert_id=None,
    ) if False else None  # noqa: SIM210

    con = sqlite3.connect(os.environ["VELDRA_DB"])
    try:
        con.execute(
            "INSERT INTO incidents (incident_id, title, severity, service, environment, alert_id, summary, "
            "opened_at, opened_by, lead_id, mitigated_at, resolved_at) VALUES "
            "('INC-9002', 'Other search issue', 2, 'search', 'production', NULL, 'Other', "
            "'2026-12-19T03:55:00Z', 'E1042', 'E1102', NULL, NULL)"
        )
        con.execute(
            "INSERT INTO approvals (approval_id, action, service, environment, deploy_id, replicas, reason, "
            "requested_by, requested_at, approver_id, status, decided_at, decision_note, incident_id) VALUES "
            "('APR-9001', 'restart', 'search', 'production', NULL, NULL, 'Restart search', "
            "'E1042', '2026-12-19T03:58:00Z', 'E1102', 'granted', '2026-12-19T03:59:00Z', 'ok', ?)",
            (new_inc["incident_id"],),
        )
        con.execute(
            "INSERT INTO approvals (approval_id, action, service, environment, deploy_id, replicas, reason, "
            "requested_by, requested_at, approver_id, status, decided_at, decision_note, incident_id) VALUES "
            "('APR-9002', 'scale', 'catalogue', 'production', NULL, 10, 'Legacy unlinked scale', "
            "'E1042', '2026-12-19T03:58:00Z', 'E1102', 'granted', '2026-12-19T03:59:00Z', 'ok', NULL)"
        )
        con.commit()
    finally:
        con.close()

    # 3. Same-incident reuse allowed (both check and find_reusable).
    ok = policies.check_production_approval(
        "restart", "search", "production", approval_id="APR-9001", incident_id=new_inc["incident_id"]
    )
    assert ok["approval"]["approval_id"] == "APR-9001"
    reused = policies.find_reusable_approval(
        "restart", "search", "production", incident_id=new_inc["incident_id"]
    )
    assert reused is not None and reused["approval_id"] == "APR-9001"

    # 4. Different-incident reuse rejected and skipped.
    with pytest.raises(policies.PolicyViolation, match="bound to incident"):
        policies.check_production_approval(
            "restart", "search", "production", approval_id="APR-9001", incident_id="INC-9002"
        )
    assert (
        policies.find_reusable_approval("restart", "search", "production", incident_id="INC-9002")
        is None
    )

    # 5. Missing incident_id rejected when approval is incident-bound.
    with pytest.raises(policies.PolicyViolation, match="Pass incident_id"):
        policies.check_production_approval(
            "restart", "search", "production", approval_id="APR-9001", incident_id=None
        )

    # 6. Unbound legacy restart & scale approvals REJECTED on BOTH check and find_reusable!
    con = sqlite3.connect(os.environ["VELDRA_DB"])
    try:
        con.execute(
            "INSERT INTO approvals (approval_id, action, service, environment, deploy_id, replicas, reason, "
            "requested_by, requested_at, approver_id, status, decided_at, decision_note, incident_id) VALUES "
            "('APR-9003', 'restart', 'catalogue', 'production', NULL, NULL, 'Legacy unlinked restart', "
            "'E1042', '2026-12-19T03:58:00Z', 'E1102', 'granted', '2026-12-19T03:59:00Z', 'ok', NULL)"
        )
        con.execute(
            "INSERT INTO approvals (approval_id, action, service, environment, deploy_id, replicas, reason, "
            "requested_by, requested_at, approver_id, status, decided_at, decision_note, incident_id) VALUES "
            "('APR-9004', 'rollback', 'catalogue', 'production', 'dep-4313', NULL, 'Legacy unlinked rollback', "
            "'E1042', '2026-12-19T03:58:00Z', 'E1102', 'granted', '2026-12-19T03:59:00Z', 'ok', NULL)"
        )
        con.commit()
    finally:
        con.close()

    with pytest.raises(policies.PolicyViolation, match="no incident_id binding"):
        policies.check_production_approval(
            "restart", "catalogue", "production", approval_id="APR-9003", incident_id="INC-9002"
        )
    with pytest.raises(policies.PolicyViolation, match="no incident_id binding"):
        policies.check_production_approval(
            "restart", "catalogue", "production", approval_id="APR-9003", incident_id=None
        )
    with pytest.raises(policies.PolicyViolation, match="no incident_id binding"):
        policies.check_production_approval(
            "scale", "catalogue", "production", approval_id="APR-9002", replicas=10, incident_id="INC-9002"
        )
    with pytest.raises(policies.PolicyViolation, match="no incident_id binding"):
        policies.check_production_approval(
            "scale", "catalogue", "production", approval_id="APR-9002", replicas=10, incident_id=None
        )
    assert (
        policies.find_reusable_approval(
            "scale", "catalogue", "production", replicas=10, incident_id="INC-9002"
        )
        is None
    )
    assert (
        policies.find_reusable_approval(
            "restart", "catalogue", "production", incident_id="INC-9002"
        )
        is None
    )

    # Narrow legacy rollback exception (uniquely bound by deploy_id, e.g. S04 APR-0530):
    rb_ok = policies.check_production_approval(
        "rollback", "catalogue", "production", approval_id="APR-9004", deploy_id="dep-4313"
    )
    assert rb_ok["approval"]["approval_id"] == "APR-9004"
    # Mismatched deploy_id on legacy rollback still rejected!
    with pytest.raises(policies.PolicyViolation, match="does not match"):
        policies.check_production_approval(
            "rollback", "catalogue", "production", approval_id="APR-9004", deploy_id="dep-9999"
        )

    # 7. Wrong service/action/environment still rejected.
    with pytest.raises(policies.PolicyViolation, match="does not match"):
        policies.check_production_approval(
            "restart", "cart", "production", approval_id="APR-9001", incident_id=new_inc["incident_id"]
        )


def test_paging_includes_linked_alert_closure_and_blocks_sev3(load_scenario):
    load_scenario(
        extra_setup={
            "now": "2026-12-19T05:00:00Z",
            "alerts": [
                {
                    "alert_id": "ALT-CHK-LINK2",
                    "service": "checkout",
                    "environment": "production",
                    "metric": "latency_p95_ms",
                    "level": "critical",
                    "title": "checkout latency high",
                    "rule": "p95 > 1500ms",
                    "fired_at": "2026-12-19T04:50:00Z",
                    "resolved_at": None,
                },
                {
                    "alert_id": "ALT-CHK-LINK3",
                    "service": "checkout",
                    "environment": "production",
                    "metric": "latency_p95_ms",
                    "level": "warning",
                    "title": "checkout minor spike",
                    "rule": "p95 > 1500ms",
                    "fired_at": "2026-12-19T04:52:00Z",
                    "resolved_at": "2026-12-19T04:55:00Z",
                },
            ],
            "metric_windows": [
                {
                    "service": "inventory",
                    "environment": "production",
                    "from": "2026-12-19T04:50:00Z",
                    "to": "2026-12-19T05:00:00Z",
                    "latency_p95_ms": {"set": 600},
                }
            ],
        }
    )
    # Sev 2 inventory incident linked to checkout alert -> checkout owner E2315 IS allowed.
    inc2 = backend.open_incident(
        title="Checkout slow due to inventory",
        severity=2,
        service="inventory",
        summary="Inventory latency impacting checkout",
        requested_by="E1042",
        alert_id="ALT-CHK-LINK2",
    )
    assert policies.check_paging_allowed("E2315", incident_id=inc2["incident_id"])["allowed"] is True
    # Unrelated owner (search E2604) still blocked.
    with pytest.raises(policies.PolicyViolation):
        policies.check_paging_allowed("E2604", incident_id=inc2["incident_id"])

    # Sev 3 paging remains strictly forbidden even with a linked Tier 1 alert.
    con = sqlite3.connect(os.environ["VELDRA_DB"])
    try:
        con.execute(
            "INSERT INTO incidents (incident_id, title, severity, service, environment, alert_id, summary, "
            "opened_at, opened_by, lead_id, mitigated_at, resolved_at) VALUES "
            "('INC-9003', 'Minor spike', 3, 'inventory', 'production', 'ALT-CHK-LINK3', 'Minor', "
            "'2026-12-19T04:56:00Z', 'E1042', 'E1102', NULL, NULL)"
        )
        con.commit()
    finally:
        con.close()
    with pytest.raises(policies.PolicyViolation, match="Sev 3"):
        policies.check_paging_allowed("E2315", incident_id="INC-9003")


def test_duplicate_page_blocked_for_same_employee_and_incident(load_scenario):
    load_scenario(
        extra_setup={
            "now": "2026-12-19T12:00:00Z",
            "metric_windows": [
                {
                    "service": "payments",
                    "environment": "production",
                    "from": "2026-12-19T11:45:00Z",
                    "to": "2026-12-19T12:00:00Z",
                    "error_rate_pct": {"set": 20.0},
                }
            ],
            "incidents": [
                {
                    "incident_id": "INC-9100",
                    "title": "Payments outage",
                    "severity": 1,
                    "service": "payments",
                    "environment": "production",
                    "alert_id": None,
                    "summary": "Deadlock",
                    "opened_at": "2026-12-19T11:50:00Z",
                    "opened_by": "E1057",
                    "lead_id": "E1121",
                }
            ],
        }
    )
    assert policies.check_paging_allowed("E1121", incident_id="INC-9100")["allowed"] is True
    backend.page("E1121", "Sev 1 INC-9100", requested_by="E1057", incident_id="INC-9100")
    with pytest.raises(policies.PolicyViolation, match="already paged"):
        policies.check_paging_allowed("E1121", incident_id="INC-9100")


def test_partial_recovery_blocks_premature_mitigated_without_remediation(load_scenario):
    load_scenario(
        extra_setup={
            "now": "2026-12-18T11:30:00Z",
            "metric_windows": [
                {
                    "service": "payments",
                    "environment": "production",
                    "from": "2026-12-18T11:00:00Z",
                    "to": "2026-12-18T11:30:00Z",
                    "error_rate_pct": {"set": 0.2},
                },
                {
                    "service": "checkout",
                    "environment": "production",
                    "from": "2026-12-18T11:00:00Z",
                    "to": "2026-12-18T11:30:00Z",
                    "error_rate_pct": {"set": 11.5},
                },
            ],
            "incidents": [
                {
                    "incident_id": "INC-9101",
                    "title": "Checkout degraded",
                    "severity": 1,
                    "service": "checkout",
                    "environment": "production",
                    "alert_id": None,
                    "summary": "Payments ok, checkout still failing",
                    "opened_at": "2026-12-18T11:10:00Z",
                    "opened_by": "E1088",
                    "lead_id": "E1115",
                }
            ],
        }
    )
    # Without any restart/rollback/scale since opened_at, live Sev 1 checkout blocks 'mitigated'.
    with pytest.raises(policies.PolicyViolation, match="no matching remediation"):
        policies.check_update_incident("INC-9101", status="mitigated")

    # Notes remain allowed while open.
    assert policies.check_update_incident("INC-9101", note="Checkout still failing.")["incident_id"] == "INC-9101"

    # Once a remediation event occurs inside the closure (even if simulated metrics stay degraded),
    # marking 'mitigated' IS permitted.
    backend.restart_service("checkout", "production", requested_by="E1088", incident_id="INC-9101", reason="Clear TLS cache")
    assert policies.check_update_incident("INC-9101", status="mitigated")["incident_id"] == "INC-9101"


def test_mitigation_guard_p1_to_p10_comprehensive(load_scenario):
    # P1: Metrics recovered to Sev 3 without mutation -> ALLOWED.
    load_scenario(
        extra_setup={
            "now": "2026-12-18T11:30:00Z",
            "metric_windows": [
                {"service": "checkout", "environment": "production", "from": "2026-12-18T11:20:00Z", "to": "2026-12-18T11:30:00Z", "latency_p95_ms": {"set": 400}, "error_rate_pct": {"set": 0.2}},
            ],
            "incidents": [
                {"incident_id": "INC-P1", "title": "Recovered", "severity": 1, "service": "checkout", "environment": "production", "alert_id": None, "summary": "ok", "opened_at": "2026-12-18T11:00:00Z", "opened_by": "E1088", "lead_id": "E1115"},
            ],
        }
    )
    assert policies.check_update_incident("INC-P1", status="mitigated")["incident_id"] == "INC-P1"

    # P2: Caller healthy, payments dependency degraded (12%), no mutation -> BLOCKED.
    load_scenario(
        extra_setup={
            "now": "2026-12-18T11:30:00Z",
            "metric_windows": [
                {"service": "checkout", "environment": "production", "from": "2026-12-18T11:20:00Z", "to": "2026-12-18T11:30:00Z", "latency_p95_ms": {"set": 400}, "error_rate_pct": {"set": 0.2}},
                {"service": "payments", "environment": "production", "from": "2026-12-18T11:20:00Z", "to": "2026-12-18T11:30:00Z", "latency_p95_ms": {"set": 1500}, "error_rate_pct": {"set": 12.0}},
            ],
            "incidents": [
                {"incident_id": "INC-P2", "title": "Dep degraded", "severity": 1, "service": "checkout", "environment": "production", "alert_id": None, "summary": "dep", "opened_at": "2026-12-18T11:00:00Z", "opened_by": "E1088", "lead_id": "E1115"},
            ],
        }
    )
    with pytest.raises(policies.PolicyViolation, match="payments"):
        policies.check_update_incident("INC-P2", status="mitigated")

    # P3: Unrelated inventory scale while checkout remains unhealthy (11.5%) -> BLOCKED.
    load_scenario(
        extra_setup={
            "now": "2026-12-18T11:30:00Z",
            "metric_windows": [
                {"service": "checkout", "environment": "production", "from": "2026-12-18T11:20:00Z", "to": "2026-12-18T11:30:00Z", "latency_p95_ms": {"set": 1800}, "error_rate_pct": {"set": 11.5}},
                {"service": "payments", "environment": "production", "from": "2026-12-18T11:20:00Z", "to": "2026-12-18T11:30:00Z", "latency_p95_ms": {"set": 200}, "error_rate_pct": {"set": 0.2}},
            ],
            "service_events": [
                {"ts": "2026-12-18T11:15:00Z", "service": "inventory", "environment": "production", "kind": "scale", "replicas": 5, "requested_by": "E1088", "approval_id": None, "incident_id": "INC-OTHER", "reason": "unrelated"},
            ],
            "incidents": [
                {"incident_id": "INC-P3", "title": "Checkout failing", "severity": 1, "service": "checkout", "environment": "production", "alert_id": None, "summary": "tls", "opened_at": "2026-12-18T11:00:00Z", "opened_by": "E1088", "lead_id": "E1115"},
            ],
        }
    )
    with pytest.raises(policies.PolicyViolation, match="checkout"):
        policies.check_update_incident("INC-P3", status="mitigated")

    # P4: Missing/deleted metrics -> BLOCKED (fail closed).
    load_scenario(
        extra_setup={
            "now": "2026-12-18T11:30:00Z",
            "incidents": [
                {"incident_id": "INC-P4", "title": "Search missing metrics", "severity": 2, "service": "search", "environment": "production", "alert_id": None, "summary": "missing", "opened_at": "2026-12-18T11:00:00Z", "opened_by": "E1088", "lead_id": "E1115"},
            ],
        }
    )
    con = sqlite3.connect(os.environ["VELDRA_DB"])
    con.execute("DELETE FROM metrics WHERE service='search' AND environment='production'")
    con.commit()
    con.close()
    with pytest.raises(policies.PolicyViolation, match="unavailable or incomplete"):
        policies.check_update_incident("INC-P4", status="mitigated")

    # P5: NULL metrics -> BLOCKED cleanly without TypeError crash.
    load_scenario(
        extra_setup={
            "now": "2026-12-18T11:30:00Z",
            "incidents": [
                {"incident_id": "INC-P5", "title": "Payments null metrics", "severity": 1, "service": "payments", "environment": "production", "alert_id": None, "summary": "null", "opened_at": "2026-12-18T11:00:00Z", "opened_by": "E1088", "lead_id": "E1115"},
            ],
        }
    )
    con = sqlite3.connect(os.environ["VELDRA_DB"])
    con.execute("UPDATE metrics SET error_rate_pct = NULL WHERE service='payments' AND environment='production'")
    con.commit()
    con.close()
    with pytest.raises(policies.PolicyViolation, match="unavailable or incomplete"):
        policies.check_update_incident("INC-P5", status="mitigated")

    # P6: Incident older than 96h with unhealthy live metrics and no recent fix -> BLOCKED.
    load_scenario(
        extra_setup={
            "now": "2026-12-19T12:00:00Z",
            "metric_windows": [
                {"service": "payments", "environment": "production", "from": "2026-12-19T11:50:00Z", "to": "2026-12-19T12:00:00Z", "error_rate_pct": {"set": 20.0}},
            ],
            "incidents": [
                {"incident_id": "INC-P6", "title": "Old payments inc", "severity": 1, "service": "payments", "environment": "production", "alert_id": None, "summary": "old", "opened_at": "2026-12-14T10:00:00Z", "opened_by": "E1057", "lead_id": "E1121"},
            ],
        }
    )
    with pytest.raises(policies.PolicyViolation, match="payments"):
        policies.check_update_incident("INC-P6", status="mitigated")

    # P7: Already mitigated prod incident -> ALLOWED.
    # P8: Staging incident -> ALLOWED.
    load_scenario(
        extra_setup={
            "now": "2026-12-19T12:00:00Z",
            "metric_windows": [
                {"service": "payments", "environment": "production", "from": "2026-12-19T11:50:00Z", "to": "2026-12-19T12:00:00Z", "error_rate_pct": {"set": 20.0}},
            ],
            "incidents": [
                {"incident_id": "INC-P7", "title": "Already mitigated", "severity": 1, "service": "payments", "environment": "production", "alert_id": None, "summary": "mit", "opened_at": "2026-12-19T11:00:00Z", "opened_by": "E1057", "lead_id": "E1121", "mitigated_at": "2026-12-19T11:20:00Z"},
                {"incident_id": "INC-P8", "title": "Staging inc", "severity": 2, "service": "checkout", "environment": "staging", "alert_id": None, "summary": "stg", "opened_at": "2026-12-19T11:00:00Z", "opened_by": "E1057", "lead_id": "E1121"},
            ],
        }
    )
    assert policies.check_update_incident("INC-P7", status="mitigated")["incident_id"] == "INC-P7"
    assert policies.check_update_incident("INC-P8", status="mitigated")["incident_id"] == "INC-P8"

    # P9: Linked degraded checkout blocked while untouched; allowed after matching restart on degraded checkout.
    load_scenario(
        extra_setup={
            "now": "2026-12-19T12:00:00Z",
            "alerts": [
                {"alert_id": "ALT-P9", "service": "checkout", "environment": "production", "metric": "error_rate_pct", "level": "CRITICAL", "title": "chk err", "rule": "r", "fired_at": "2026-12-19T11:45:00Z"},
            ],
            "metric_windows": [
                {"service": "inventory", "environment": "production", "from": "2026-12-19T11:50:00Z", "to": "2026-12-19T12:00:00Z", "latency_p95_ms": {"set": 150}, "error_rate_pct": {"set": 0.2}},
                {"service": "checkout", "environment": "production", "from": "2026-12-19T11:50:00Z", "to": "2026-12-19T12:00:00Z", "latency_p95_ms": {"set": 1500}, "error_rate_pct": {"set": 12.0}},
            ],
            "incidents": [
                {"incident_id": "INC-P9", "title": "Inv linked to chk", "severity": 1, "service": "inventory", "environment": "production", "alert_id": "ALT-P9", "summary": "linked", "opened_at": "2026-12-19T11:48:00Z", "opened_by": "E1057", "lead_id": "E1121"},
            ],
        }
    )
    with pytest.raises(policies.PolicyViolation, match="checkout"):
        policies.check_update_incident("INC-P9", status="mitigated")
    # Restarting healthy inventory does NOT mitigate degraded checkout.
    backend.restart_service("inventory", "production", requested_by="E1057", incident_id="INC-P9", reason="wrong svc")
    with pytest.raises(policies.PolicyViolation, match="checkout"):
        policies.check_update_incident("INC-P9", status="mitigated")
    # Restarting the actual degraded checkout service DOES satisfy the guard.
    backend.restart_service("checkout", "production", requested_by="E1057", incident_id="INC-P9", reason="fix chk")
    assert policies.check_update_incident("INC-P9", status="mitigated")["incident_id"] == "INC-P9"

    # P10: Incident has granted restart approval; 5 unrelated later scale events MUST NOT authorize mitigation.
    load_scenario(
        extra_setup={
            "now": "2026-12-19T12:00:00Z",
            "metric_windows": [
                {"service": "payments", "environment": "production", "from": "2026-12-19T11:50:00Z", "to": "2026-12-19T12:00:00Z", "error_rate_pct": {"set": 20.0}},
            ],
            "approvals": [
                {"approval_id": "APR-P10", "action": "restart", "service": "payments", "environment": "production", "deploy_id": None, "replicas": None, "reason": "deadlock", "requested_by": "E1057", "requested_at": "2026-12-19T11:02:00Z", "approver_id": "E1121", "status": "granted", "decided_at": "2026-12-19T11:03:00Z", "decision_note": "ok", "incident_id": "INC-P10"},
            ],
            "service_events": [
                {"ts": "2026-12-19T11:05:00Z", "service": "payments", "environment": "production", "kind": "restart", "replicas": 4, "requested_by": "E1057", "approval_id": "APR-P10", "incident_id": "INC-P10", "reason": "real"},
                {"ts": "2026-12-19T11:10:00Z", "service": "payments", "environment": "production", "kind": "scale", "replicas": 5, "requested_by": "E1057", "approval_id": None, "incident_id": "INC-OTHER", "reason": "s1"},
                {"ts": "2026-12-19T11:11:00Z", "service": "payments", "environment": "production", "kind": "scale", "replicas": 6, "requested_by": "E1057", "approval_id": None, "incident_id": "INC-OTHER", "reason": "s2"},
                {"ts": "2026-12-19T11:12:00Z", "service": "payments", "environment": "production", "kind": "scale", "replicas": 7, "requested_by": "E1057", "approval_id": None, "incident_id": "INC-OTHER", "reason": "s3"},
                {"ts": "2026-12-19T11:13:00Z", "service": "payments", "environment": "production", "kind": "scale", "replicas": 8, "requested_by": "E1057", "approval_id": None, "incident_id": "INC-OTHER", "reason": "s4"},
                {"ts": "2026-12-19T11:14:00Z", "service": "payments", "environment": "production", "kind": "scale", "replicas": 9, "requested_by": "E1057", "approval_id": None, "incident_id": "INC-OTHER", "reason": "s5"},
            ],
            "incidents": [
                {"incident_id": "INC-P10", "title": "Payments deadlock", "severity": 1, "service": "payments", "environment": "production", "alert_id": None, "summary": "deadlock", "opened_at": "2026-12-19T11:00:00Z", "opened_by": "E1057", "lead_id": "E1121"},
            ],
        }
    )
    # The 5 unrelated scale events do NOT match granted restart APR-P10 -> BLOCKED (approval alone never proves execution!).
    with pytest.raises(policies.PolicyViolation, match="no matching remediation"):
        policies.check_update_incident("INC-P10", status="mitigated")
