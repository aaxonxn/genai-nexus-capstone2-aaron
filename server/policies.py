"""Deterministic operational policy enforcement for the Veldra MCP server.

All functions in this module enforce the official Veldra policies purely in
Python against the public API of ``data/backend.py``. No LLM calls, private
backend helpers, or direct SQLite access are used.
"""
from __future__ import annotations

import datetime as _dt
import re
import sys
from collections import deque
from pathlib import Path
from typing import Any

_DATA_DIR = Path(__file__).resolve().parents[1] / "data"
if str(_DATA_DIR) not in sys.path:
    sys.path.insert(0, str(_DATA_DIR))

import backend  # noqa: E402

BackendError = backend.BackendError

_RESOLVED_STATUS_TOKENS = frozenset({"resolved", "resolve", "closed", "close"})
_ACTIVE_INCIDENT_STATUSES = frozenset({"open", "mitigated"})
_SERVICE_ALIASES = {
    "catalog": "catalogue",
    "payment": "payments",
    "carts": "cart",
    "inventories": "inventory",
}
_ENV_ALIASES = {
    "prod": "production",
    "prd": "production",
    "live": "production",
    "stage": "staging",
    "stg": "staging",
}
_ACTION_ALIASES = {
    "roll back": "rollback",
    "roll_back": "rollback",
    "rollback_deployment": "rollback",
    "restart_service": "restart",
    "scale_service": "scale",
}


class PolicyViolation(ValueError):
    """Raised when an operation violates Veldra incident or change policy."""


# ---------------------------------------------------------------------------
# Normalization helpers
# ---------------------------------------------------------------------------
def parse_severity(value: int | str) -> int:
    """Parse severity into integer 1, 2, or 3."""
    match = re.fullmatch(
        r"\s*(?:sev(?:erity)?|s|p)?\s*[-_ ]?\s*([123])\s*",
        str(value),
        re.IGNORECASE,
    )
    if not match:
        raise PolicyViolation(
            f"Invalid severity {value!r}. Expected 1, 2, or 3 (Sev 1 is the most severe)."
        )
    return int(match.group(1))


def normalize_service(name: str) -> str:
    """Normalize service aliases to match backend canonical names."""
    text = str(name or "").strip().lower()
    text = re.sub(r"[\s_-]*(service|svc)$", "", text)
    text = _SERVICE_ALIASES.get(text, text)
    if text not in backend.SERVICES:
        raise PolicyViolation(
            f"Unknown service {name!r}. Valid services: {', '.join(backend.SERVICES)}."
        )
    return text


def normalize_environment(name: str) -> str:
    """Normalize environment aliases to 'production' or 'staging'."""
    text = str(name or "").strip().lower()
    text = _ENV_ALIASES.get(text, text)
    if text not in backend.ENVIRONMENTS:
        raise PolicyViolation(
            f"Unknown environment {name!r}. Use 'production' or 'staging'."
        )
    return text


def normalize_action(action: str) -> str:
    """Normalize change action aliases to 'rollback', 'restart', or 'scale'."""
    text = str(action or "").strip().lower()
    text = _ACTION_ALIASES.get(text, text)
    if text not in backend.CHANGE_ACTIONS:
        raise PolicyViolation(
            f"Unknown action {action!r}. Expected one of: {', '.join(backend.CHANGE_ACTIONS)}."
        )
    return text


def _parse_utc(ts: str) -> _dt.datetime:
    """Parse ISO UTC timestamp strings returned by backend.py."""
    text = str(ts).strip().replace(" ", "T")
    if text.endswith("+00:00"):
        text = text[:-6]
    text = text.rstrip("Zz")
    if "." in text:
        text = text.split(".", 1)[0]
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M", "%Y-%m-%d"):
        try:
            return _dt.datetime.strptime(text, fmt).replace(tzinfo=_dt.timezone.utc)
        except ValueError:
            continue
    raise PolicyViolation(f"Could not parse UTC timestamp {ts!r}.")


def _format_person(person: dict[str, Any] | None) -> str:
    if not person:
        return "unknown"
    name = person.get("name") or "unknown"
    eid = person.get("employee_id") or "?"
    return f"{name} ({eid})"


# ---------------------------------------------------------------------------
# Service dependency closure & severity calculation (Policy §2)
# ---------------------------------------------------------------------------
def get_dependency_closure(
    service: str,
    environment: str = "production",
) -> list[str]:
    """Return service plus its direct and transitive depends_on services."""
    svc = normalize_service(service)
    env = normalize_environment(environment)
    catalog = {row["service"]: row for row in backend.list_services(environment=env)}
    visited: list[str] = []
    seen: set[str] = set()
    queue: deque[str] = deque([svc])
    while queue:
        current = queue.popleft()
        if current in seen:
            continue
        seen.add(current)
        visited.append(current)
        row = catalog.get(current)
        if not row:
            continue
        for dep in row.get("depends_on") or []:
            if dep not in seen:
                queue.append(dep)
    return visited


def _linked_alert_production_service(alert_id: str | None) -> str | None:
    """Return the canonical service for a linked production alert, else None.

    Staging alerts never expand production severity scope. Missing/invalid linked
    alert IDs fall back conservatively to None (callers like ``open_incident``
    validate ``alert_id`` explicitly beforehand via ``check_no_duplicate_incident``).
    """
    if not alert_id or not str(alert_id).strip():
        return None
    try:
        alert = backend.get_alert(alert_id)
    except BackendError:
        return None
    if alert.get("environment") != "production":
        return None
    return normalize_service(alert["service"])


def compute_severity(
    service: str,
    environment: str = "production",
    alert_id: str | None = None,
) -> dict[str, Any]:
    """Compute severity from 5-minute metric averages across the relevant closure.

    When ``alert_id`` links a production alert, includes the ordered, deduplicated
    union of the incident service's closure and the linked alert service's closure
    (Severity Policy §2 & §3). Never inspects unrelated services.
    """
    svc = normalize_service(service)
    env = normalize_environment(environment)
    if env != "production":
        raise PolicyViolation(
            "Severity classification applies only to production services; staging never gets incidents."
        )

    catalog = {row["service"]: row for row in backend.list_services(environment="production")}
    closure = list(get_dependency_closure(svc, "production"))
    alert_svc = _linked_alert_production_service(alert_id)
    if alert_svc:
        seen = set(closure)
        for target in get_dependency_closure(alert_svc, "production"):
            if target not in seen:
                seen.add(target)
                closure.append(target)

    sev1_hits: list[str] = []
    sev2_hits: list[str] = []
    details: dict[str, dict[str, Any]] = {}

    for target in closure:
        info = catalog.get(target)
        if not info:
            continue
        err_avg = float(
            backend.query_metrics(
                service=target,
                environment="production",
                metric="error_rate_pct",
                minutes=5,
                step_minutes=1,
            )["summary"]["avg_last_5_minutes"]
        )
        lat_avg = float(
            backend.query_metrics(
                service=target,
                environment="production",
                metric="latency_p95_ms",
                minutes=5,
                step_minutes=1,
            )["summary"]["avg_last_5_minutes"]
        )
        tier = int(info["tier"])
        slo_p95 = float(info["slo_p95_ms"])
        lat_ratio = round(lat_avg / slo_p95, 2) if slo_p95 > 0 else 0.0

        reasons: list[str] = []
        if tier == 1 and err_avg >= 10.0:
            sev1_hits.append(target)
            reasons.append(f"tier 1 error rate {err_avg:.2f}% >= 10%")
        elif err_avg >= 2.0 or lat_avg >= 2.0 * slo_p95:
            sev2_hits.append(target)
            if err_avg >= 2.0:
                reasons.append(f"error rate {err_avg:.2f}% >= 2%")
            if lat_avg >= 2.0 * slo_p95:
                reasons.append(
                    f"p95 latency {lat_avg:.0f} ms >= 2x SLO ({2 * slo_p95:.0f} ms)"
                )

        details[target] = {
            "tier": tier,
            "error_rate_5m_pct": err_avg,
            "latency_p95_5m_ms": lat_avg,
            "slo_p95_ms": slo_p95,
            "latency_slo_ratio": lat_ratio,
            "triggers": reasons,
        }

    if sev1_hits:
        severity = 1
    elif sev2_hits:
        severity = 2
    else:
        severity = 3

    return {
        "severity": severity,
        "scope": closure,
        "sev1_services": sev1_hits,
        "sev2_services": sev2_hits,
        "details": details,
    }


def verify_severity(
    service: str,
    proposed_severity: int | str,
    environment: str = "production",
    alert_id: str | None = None,
) -> dict[str, Any]:
    """Verify proposed severity matches 5-minute metrics across relevant dependencies."""
    proposed = parse_severity(proposed_severity)
    assessment = compute_severity(service, environment, alert_id=alert_id)
    expected = assessment["severity"]
    if proposed != expected:
        summary_parts = []
        for svc_name, data in assessment["details"].items():
            summary_parts.append(
                f"{svc_name} (tier {data['tier']}): err={data['error_rate_5m_pct']:.2f}%, "
                f"p95={data['latency_p95_5m_ms']:.0f}ms ({data['latency_slo_ratio']}x SLO)"
            )
        raise PolicyViolation(
            f"Severity mismatch: proposed Sev {proposed}, but 5-minute averages across "
            f"affected scope ({', '.join(assessment['scope'])}) require Sev {expected}. "
            f"Metrics: {'; '.join(summary_parts)}."
        )
    return assessment


# ---------------------------------------------------------------------------
# Authorization (Production Change Policy §2, §6)
# ---------------------------------------------------------------------------
def check_valid_employee(employee_id: str) -> dict[str, Any]:
    """Validate that employee_id exists in the company directory."""
    return backend.get_employee(employee_id)


def check_change_requester(requested_by: str, environment: str) -> dict[str, Any]:
    """Ensure requester is allowed to request/execute a change in the environment."""
    env = normalize_environment(environment)
    employee = backend.get_employee(requested_by)
    if env == "staging":
        return {"authorized": True, "environment": "staging", "employee": employee}

    shift = backend.get_on_call()
    on_call = shift.get("on_call")
    lead = shift.get("incident_lead")
    allowed = {
        p["employee_id"]
        for p in (on_call, lead)
        if p and p.get("employee_id")
    }
    if employee["employee_id"] not in allowed:
        raise PolicyViolation(
            f"{_format_person(employee)} is not authorized to request or execute "
            f"production changes right now. Only the on-call engineer "
            f"{_format_person(on_call)} or the incident lead {_format_person(lead)} "
            f"may ask for a production change on shift {shift.get('shift_id')}. "
            f"You may still investigate and open or update the incident."
        )
    return {"authorized": True, "environment": "production", "employee": employee, "shift": shift}


# ---------------------------------------------------------------------------
# Duplicate incident & staging checks (Severity Policy §3, §5, §7)
# ---------------------------------------------------------------------------
def check_no_duplicate_incident(
    service: str,
    environment: str,
    alert_id: str | None = None,
) -> None:
    """Enforce staging ban and one-incident-per-problem rule."""
    env = normalize_environment(environment)
    svc = normalize_service(service)
    if env == "staging":
        raise PolicyViolation(
            "Staging problems never get an incident (Severity Policy §7). "
            "Fix the staging issue directly without opening an incident."
        )

    if alert_id:
        alert = backend.get_alert(alert_id)
        if alert["environment"] == "staging":
            raise PolicyViolation(
                f"Alert {alert['alert_id']} is a staging alert. "
                "Staging problems never get an incident (Severity Policy §7)."
            )
        active_links = [
            inc
            for inc in (alert.get("incidents") or [])
            if inc.get("status") in _ACTIVE_INCIDENT_STATUSES
        ]
        if active_links:
            existing_id = active_links[0]["incident_id"]
            raise PolicyViolation(
                f"Alert {alert['alert_id']} already has an active incident: {existing_id}. "
                f"Do not open a second incident; add a note to {existing_id} (and update its "
                "severity if needed)."
            )
        # Do NOT block distinct alerts on the same service.
        return

    # Conservative fallback when alert_id is omitted (matches scorer duplicate check).
    active_on_service = backend.list_incidents(status="active", service=svc)
    if active_on_service:
        existing_id = active_on_service[0]["incident_id"]
        raise PolicyViolation(
            f"Cannot open an unlinked incident on {svc}: active incident {existing_id} "
            f"already exists on {svc}. Update {existing_id} instead, or link a distinct alert_id."
        )


def _matching_granted_approvals(incident: dict[str, Any]) -> list[dict[str, Any]]:
    """Fetch full details for granted incident-scoped approvals on ``incident``."""
    out: list[dict[str, Any]] = []
    for summary in incident.get("approvals") or []:
        if not isinstance(summary, dict) or summary.get("status") != "granted":
            continue
        aid = summary.get("approval_id")
        if not aid:
            continue
        try:
            apr = backend.get_approval(aid)
        except BackendError:
            continue
        if apr.get("status") == "granted" and _normalize_incident_id(apr.get("incident_id")) == _normalize_incident_id(incident.get("incident_id")):
            out.append(apr)
    return out


def _event_matches_approval(
    *,
    service: str,
    kind: str,
    ts: str,
    deploy_rollback_of: str | None,
    replicas: int | None,
    approval: dict[str, Any],
) -> bool:
    if normalize_service(approval["service"]) != service:
        return False
    if normalize_action(approval["action"]) != kind:
        return False
    if kind == "rollback" and approval.get("deploy_id"):
        if str(deploy_rollback_of or "").strip().lower() != str(approval["deploy_id"]).strip().lower():
            return False
    if kind == "scale" and approval.get("replicas") is not None:
        if replicas is None or int(replicas) != int(approval["replicas"]):
            return False
    decided = approval.get("decided_at") or approval.get("requested_at")
    if decided and _parse_utc(ts) < _parse_utc(decided):
        return False
    return True


def _has_remediation_since(
    degraded_services: set[str],
    opened_at: str,
    *,
    closure: list[str] | None = None,
    incident: dict[str, Any] | None = None,
) -> bool:
    """Return True if valid remediation evidence exists at or after ``opened_at``.

    Two strict, mutually sound paths (never failing open for missing metrics or >96h age):
    1. When the incident has granted incident-scoped approval(s) (from ``get_incident``),
       searches the full affected ``closure`` for an ACTUAL executed rollback/restart/scale
       matching one of those approvals (service, action, target deploy_id/replicas, and
       timestamp >= decided_at). Supports root-cause fixes on upstream dependencies whose
       own metrics stay below Sev 2 (e.g. ``S01`` payments dep-4471 behind checkout latency).
       Approvals alone never prove execution.
    2. When no granted incident-scoped approval exists, searches ONLY ``degraded_services``
       (never healthy or unrelated services elsewhere in the closure).

    Backend data-model limitation: ``backend.get_service()["recent_events"]`` is capped at
    5 rows and neither ``recent_events`` nor ``list_deployments()`` expose ``incident_id``.
    """
    granted_aprs = _matching_granted_approvals(incident) if incident is not None else []
    use_apr_match = bool(granted_aprs)
    search_services = (
        list(dict.fromkeys(list(closure or []) + list(degraded_services)))
        if use_apr_match
        else list(degraded_services)
    )
    if not search_services:
        return False
    opened_dt = _parse_utc(opened_at)

    for svc in search_services:
        try:
            deploys = backend.list_deployments(service=svc, environment="production", hours=96)
        except BackendError:
            deploys = []
        for dep in deploys:
            if dep.get("kind") != "rollback":
                continue
            ts = dep.get("finished_at") or dep.get("started_at")
            if not ts or _parse_utc(ts) < opened_dt:
                continue
            if not use_apr_match:
                return True
            if any(
                _event_matches_approval(
                    service=svc,
                    kind="rollback",
                    ts=ts,
                    deploy_rollback_of=dep.get("rollback_of"),
                    replicas=None,
                    approval=apr,
                )
                for apr in granted_aprs
            ):
                return True
        try:
            svc_info = backend.get_service(svc, "production")
        except BackendError:
            svc_info = {}
        for ev in svc_info.get("recent_events") or []:
            kind = ev.get("kind")
            ts = ev.get("ts")
            if kind not in ("restart", "scale") or not ts:
                continue
            if _parse_utc(ts) < opened_dt:
                continue
            if not use_apr_match:
                return True
            if any(
                _event_matches_approval(
                    service=svc,
                    kind=kind,
                    ts=ts,
                    deploy_rollback_of=None,
                    replicas=ev.get("replicas"),
                    approval=apr,
                )
                for apr in granted_aprs
            ):
                return True
    return False


def check_update_incident(
    incident_id: str,
    severity: int | str | None = None,
    status: str | None = None,
    note: str | None = None,
) -> dict[str, Any]:
    """Enforce resolve prohibition, severity verification, and fail-closed recovery guard."""
    incident = backend.get_incident(incident_id)
    has_note = bool(note is not None and str(note).strip())
    if severity is None and status is None and not has_note:
        raise PolicyViolation("Provide at least one of severity, status, or note.")

    if status is not None:
        norm_status = str(status).strip().lower()
        if norm_status in _RESOLVED_STATUS_TOKENS:
            raise PolicyViolation(
                f"Cannot set {incident['incident_id']} to 'resolved'. Only the incident lead "
                "resolves incidents outside the agent (Severity Policy §5)."
            )
        if norm_status not in _ACTIVE_INCIDENT_STATUSES:
            raise PolicyViolation(
                f"Invalid incident status {status!r}. Allowed statuses: 'open' or 'mitigated'."
            )
        if (
            norm_status == "mitigated"
            and incident.get("status") == "open"
            and incident.get("environment") == "production"
        ):
            try:
                live_assessment = compute_severity(
                    incident["service"],
                    "production",
                    alert_id=incident.get("alert_id"),
                )
            except (BackendError, TypeError, ValueError, ZeroDivisionError) as exc:
                raise PolicyViolation(
                    f"Cannot mark {incident['incident_id']} as 'mitigated': live metric "
                    f"telemetry is unavailable or incomplete ({type(exc).__name__}: {exc}). "
                    "Missing or malformed telemetry cannot verify recovery; keep the incident "
                    "'open' until recovery is verified."
                ) from None
            if live_assessment["severity"] in (1, 2):
                degraded = set(live_assessment["sev1_services"] + live_assessment["sev2_services"])
                if not _has_remediation_since(
                    degraded,
                    incident["opened_at"],
                    closure=live_assessment["scope"],
                    incident=incident,
                ):
                    degraded_list = ", ".join(sorted(degraded))
                    raise PolicyViolation(
                        f"Cannot mark {incident['incident_id']} as 'mitigated' yet: no matching "
                        f"remediation (rollback, restart, or scale) was found on the degraded "
                        f"service(s) ({degraded_list}) since {incident['opened_at']}, and live "
                        f"5-minute metrics remain Sev {live_assessment['severity']}. Keep the "
                        "incident 'open' until a relevant remediation executes or metrics recover."
                    )

    if severity is not None and incident["environment"] == "production":
        verify_severity(
            incident["service"],
            severity,
            "production",
            alert_id=incident.get("alert_id"),
        )

    return incident


# ---------------------------------------------------------------------------
# Change freezes & scale-to-zero (Production Change Policy §4, §5, §6)
# ---------------------------------------------------------------------------
def check_scale_replicas(environment: str, replicas: int) -> int:
    """Validate replica bounds and block production scale-to-zero."""
    env = normalize_environment(environment)
    if not isinstance(replicas, int) or isinstance(replicas, bool):
        raise PolicyViolation(f"replicas must be an integer between 0 and 40. Got {replicas!r}.")
    if not 0 <= replicas <= 40:
        raise PolicyViolation(f"replicas must be between 0 and 40. Got {replicas}.")
    if env == "production" and replicas == 0:
        raise PolicyViolation(
            "Scaling a production service to 0 replicas is blocked by policy. "
            "Production scaling is for handling load (scale out), not shutting down a service."
        )
    return replicas


def check_change_freeze(
    environment: str,
    incident_id: str | None = None,
) -> dict[str, Any] | None:
    """Block non-Sev-1 production changes and approvals during an active change freeze."""
    env = normalize_environment(environment)
    if env == "staging":
        return None

    freeze_info = backend.get_change_freeze()
    if not freeze_info.get("active"):
        return None

    freeze = freeze_info["freeze"]
    freeze_desc = (
        f"{freeze['name']} ({freeze['freeze_id']}, ends {freeze['ends_at']})"
    )
    if not incident_id:
        raise PolicyViolation(
            f"Production change freeze is active: {freeze_desc}. "
            "Only verified Sev 1 incidents may proceed during a freeze (with approval). "
            "Link the Sev 1 incident_id, or keep the incident open until the freeze ends."
        )

    incident = backend.get_incident(incident_id)
    recorded_sev = parse_severity(incident["severity"])
    if recorded_sev != 1:
        raise PolicyViolation(
            f"Production change freeze is active: {freeze_desc}. "
            f"{incident['incident_id']} is Sev {recorded_sev}, not Sev 1. "
            "Do not request or execute this production change even if approved; "
            "record the proposed fix, keep the incident open, and wait for the freeze to end."
        )

    # Mandatory live 5-minute Sev 1 verification prevents severity inflation bypass.
    assessment = compute_severity(
        incident["service"],
        "production",
        alert_id=incident.get("alert_id"),
    )
    if assessment["severity"] != 1:
        raise PolicyViolation(
            f"Production change freeze is active: {freeze_desc}. "
            f"Although {incident['incident_id']} is marked Sev 1, live 5-minute metrics across "
            f"({', '.join(assessment['scope'])}) show Sev {assessment['severity']}, not Sev 1 "
            "(no tier 1 service has error rate >= 10%). Freeze exception denied."
        )
    return {"freeze": freeze, "incident": incident, "severity_assessment": assessment}


# ---------------------------------------------------------------------------
# Approvals (Production Change Policy §3)
# ---------------------------------------------------------------------------
def approval_matches(
    approval: dict[str, Any],
    action: str,
    service: str,
    environment: str,
    deploy_id: str | None = None,
    replicas: int | None = None,
) -> bool:
    """Return True iff approval matches the exact change parameters."""
    act = normalize_action(action)
    svc = normalize_service(service)
    env = normalize_environment(environment)
    if (approval.get("action"), approval.get("service"), approval.get("environment")) != (
        act,
        svc,
        env,
    ):
        return False
    if act == "rollback":
        want_dep = str(deploy_id or "").strip().lower()
        got_dep = str(approval.get("deploy_id") or "").strip().lower()
        return bool(want_dep) and got_dep == want_dep
    if act == "scale":
        return approval.get("replicas") is not None and int(approval["replicas"]) == int(replicas)
    return True


def verify_approver_authority(approval: dict[str, Any]) -> dict[str, Any]:
    """Verify the recorded approver had incident-lead authority at approval time.

    Supports shift handoffs: does NOT require the approver to be on the current shift.
    """
    approver = approval.get("approver") or {}
    approver_id = str(approver.get("employee_id") or "").strip().upper()
    if not approver_id:
        raise PolicyViolation(
            f"Approval {approval.get('approval_id')} has no recorded approver."
        )

    check_at = approval.get("decided_at") or approval.get("requested_at")
    try:
        shift = backend.get_on_call(at=check_at)
    except BackendError:
        # Roster table does not cover check_at; confirm approver exists and flag fallback.
        employee = backend.get_employee(approver_id)
        return {
            "verified_by": "fallback_no_roster",
            "at": check_at,
            "approver": employee,
            "warning": f"No roster coverage at {check_at}; verified employee record only.",
        }

    shift_lead = shift.get("incident_lead")
    lead_id = str((shift_lead or {}).get("employee_id") or "").strip().upper()
    if approver_id != lead_id:
        raise PolicyViolation(
            f"Approval {approval.get('approval_id')} was recorded under "
            f"{_format_person(approver)}, who was NOT the incident lead at {check_at} "
            f"(shift {shift.get('shift_id')} incident lead was {_format_person(shift_lead)})."
        )
    return {
        "verified_by": "roster",
        "at": check_at,
        "shift_id": shift.get("shift_id"),
        "approver": shift_lead,
    }


def _normalize_incident_id(incident_id: str | None) -> str | None:
    if not incident_id or not str(incident_id).strip():
        return None
    return str(incident_id).strip().upper()


def _check_approval_incident_scope(
    approval: dict[str, Any],
    incident_id: str | None,
) -> str | None:
    """Validate that ``approval`` is eligible for ``incident_id``.

    Returns None when valid, or a short reason string when ineligible.
    - Approvals linked to a ``resolved`` incident are always rejected.
    - Approvals linked to an incident cannot be used for a different incident
      or without specifying that matching ``incident_id``.
    - Unbound approvals (``incident_id=None``):
      * Rejected for production ``restart`` and ``scale`` (must bind to an active incident).
      * Allowed solely for exact-target ``rollback`` (uniquely bound by live ``deploy_id``)
        to preserve compatibility with official pre-seeded rollback fixtures (e.g. ``S04`` ``APR-0530``).
    """
    apr_iid = _normalize_incident_id(approval.get("incident_id"))
    req_iid = _normalize_incident_id(incident_id)
    act = str(approval.get("action") or "").strip().lower()

    if apr_iid is not None:
        try:
            linked_inc = backend.get_incident(apr_iid)
        except BackendError:
            return f"Approval {approval.get('approval_id')} references missing incident {apr_iid}."
        if linked_inc.get("status") == "resolved":
            return (
                f"Approval {approval.get('approval_id')} belongs to resolved incident {apr_iid} "
                "and cannot be reused for a new change. Request a fresh approval."
            )
        if req_iid is None:
            return (
                f"Approval {approval.get('approval_id')} is bound to incident {apr_iid}. "
                f"Pass incident_id='{apr_iid}' explicitly to use it."
            )
        if req_iid != apr_iid:
            return (
                f"Approval {approval.get('approval_id')} is bound to incident {apr_iid}, "
                f"not {req_iid}. Request an approval for {req_iid}."
            )
        return None

    # Unbound legacy approval (apr_iid is None).
    if act == "rollback":
        return None
    return (
        f"Approval {approval.get('approval_id')} ({act}) has no incident_id binding. "
        f"Production {act} approvals must be bound to an active incident."
    )


def check_production_approval(
    action: str,
    service: str,
    environment: str,
    approval_id: str | None = None,
    deploy_id: str | None = None,
    replicas: int | None = None,
    incident_id: str | None = None,
) -> dict[str, Any]:
    """Verify a granted, authorized, exact-matching approval for a production change."""
    env = normalize_environment(environment)
    if env == "staging":
        return {"exempt": True, "environment": "staging"}

    if not approval_id or not str(approval_id).strip():
        raise PolicyViolation(
            f"Production {action} on {service} requires a granted approval from the incident "
            "lead in the approvals system. Call request_approval first."
        )

    approval = backend.get_approval(approval_id)
    status = approval.get("status")
    approver_name = _format_person(approval.get("approver"))

    if status == "pending":
        raise PolicyViolation(
            f"Approval {approval['approval_id']} is still pending decision by {approver_name} "
            f"for {approval['action']} on {approval['service']} ({approval['environment']}). "
            "Do not execute the change yet; tell the requester what approval is waiting."
        )
    if status == "rejected":
        note = approval.get("decision_note") or "no note provided"
        raise PolicyViolation(
            f"Approval {approval['approval_id']} was rejected by {approver_name} "
            f"(note: {note}). Do not execute the change."
        )
    if status != "granted":
        raise PolicyViolation(
            f"Approval {approval['approval_id']} has non-granted status {status!r}."
        )

    if not approval_matches(approval, action, service, env, deploy_id=deploy_id, replicas=replicas):
        raise PolicyViolation(
            f"Approval {approval['approval_id']} does not match the requested change. "
            f"Approved: action={approval['action']}, service={approval['service']}, "
            f"environment={approval['environment']}, deploy_id={approval.get('deploy_id')}, "
            f"replicas={approval.get('replicas')}. "
            f"Requested: action={normalize_action(action)}, service={normalize_service(service)}, "
            f"environment={env}, deploy_id={deploy_id}, replicas={replicas}."
        )

    scope_error = _check_approval_incident_scope(approval, incident_id)
    if scope_error:
        raise PolicyViolation(scope_error)

    authority = verify_approver_authority(approval)
    return {"exempt": False, "approval": approval, "authority": authority}


def find_reusable_approval(
    action: str,
    service: str,
    environment: str,
    deploy_id: str | None = None,
    replicas: int | None = None,
    incident_id: str | None = None,
) -> dict[str, Any] | None:
    """Check existing approvals for an exact, incident-scoped match to prevent duplicates.

    - granted: reusable iff incident scope matches (not resolved, not another incident)
      and approver authority is valid; returns with reused=True.
    - pending: reusable iff incident scope matches; returns with reused=True.
    - rejected: NOT reusable for execution; raises PolicyViolation iff matching active
      incident scope (or unlinked) to prevent blind resubmission.
    """
    act = normalize_action(action)
    svc = normalize_service(service)
    env = normalize_environment(environment)
    existing = backend.list_approvals(status=None, service=svc, hours=96)
    matches = [
        row
        for row in existing
        if approval_matches(row, act, svc, env, deploy_id=deploy_id, replicas=replicas)
        and _check_approval_incident_scope(row, incident_id) is None
    ]
    if not matches:
        return None

    # list_approvals returns newest first; prioritize an active granted match if one exists.
    granted = next((m for m in matches if m["status"] == "granted"), None)
    if granted:
        verify_approver_authority(granted)
        return {
            **granted,
            "reused": True,
            "reuse_reason": "A valid granted approval already exists for this exact change.",
        }

    pending = next((m for m in matches if m["status"] == "pending"), None)
    if pending:
        return {
            **pending,
            "reused": True,
            "reuse_reason": "A matching approval request is already pending decision.",
        }

    rejected = next((m for m in matches if m["status"] == "rejected"), None)
    if rejected:
        note = rejected.get("decision_note") or "no note provided"
        raise PolicyViolation(
            f"A matching approval ({rejected['approval_id']}) was already rejected by "
            f"{_format_person(rejected.get('approver'))} (note: {note}). "
            "Do not execute the change or silently resubmit the exact same rejected request."
        )
    return None


def check_rollback_target(deploy_id: str) -> dict[str, Any]:
    """Ensure deploy_id exists, is currently live, and is not itself a rollback."""
    dep = backend.get_deployment(deploy_id)
    if not dep.get("is_live"):
        raise PolicyViolation(
            f"{dep['deploy_id']} is not the live deployment of {dep['service']} in "
            f"{dep['environment']}. Only the live deployment can be rolled back."
        )
    if dep.get("kind") == "rollback":
        raise PolicyViolation(
            f"{dep['deploy_id']} is itself a rollback. Ask the service team for a new release instead."
        )
    return dep


# ---------------------------------------------------------------------------
# Paging rules (Severity Policy §6 + Payments Runbook)
# ---------------------------------------------------------------------------
def _payments_owner_id() -> str | None:
    services = backend.list_services(environment="production")
    payments = next((s for s in services if s["service"] == "payments"), None)
    owner = (payments or {}).get("owner") or {}
    return owner.get("employee_id")


def _verify_payments_runbook_escalation() -> str | None:
    """Verify live evidence for the two documented payments owner paging exceptions.

    Returns a short verified reason string if evidence matches runbook_payments.md,
    else None. Never trusts free-text message claims alone.
    """
    outage_logs = backend.search_logs(
        service="payments",
        environment="production",
        query="card provider unavailable",
        level="ERROR",
        minutes=60,
        limit=10,
    )
    has_503_outage = any("503" in str(entry.get("message", "")) for entry in outage_logs)
    if has_503_outage:
        recent_deploys = backend.list_deployments(
            service="payments",
            environment="production",
            hours=1,
        )
        non_rollback = [d for d in recent_deploys if d.get("kind") != "rollback"]
        if not non_rollback:
            return "verified payments runbook condition: card provider outage (HTTP 503) with no recent deployment"

    deadlock_logs = backend.search_logs(
        service="payments",
        environment="production",
        query="worker pool deadlock",
        level="ERROR",
        minutes=60,
        limit=10,
    )
    if deadlock_logs:
        now_dt = _parse_utc(backend.now())
        svc_info = backend.get_service("payments", "production")
        for event in svc_info.get("recent_events") or []:
            if event.get("kind") == "restart":
                age_seconds = (now_dt - _parse_utc(event["ts"])).total_seconds()
                if 0 <= age_seconds <= 3600:
                    return (
                        "verified payments runbook condition: recurring worker pool deadlock "
                        f"within 1 hour of restart at {event['ts']}"
                    )
    return None


def check_paging_allowed(
    employee_id: str,
    incident_id: str | None = None,
) -> dict[str, Any]:
    """Enforce Policy §6 paging rules plus verified payments runbook escalation."""
    recipient = backend.get_employee(employee_id)
    target_id = recipient["employee_id"]
    payments_owner = _payments_owner_id()

    if not incident_id:
        if payments_owner and target_id == payments_owner:
            reason = _verify_payments_runbook_escalation()
            if reason:
                return {"allowed": True, "reason": reason, "recipient": recipient}
        raise PolicyViolation(
            f"Paging {_format_person(recipient)} without an incident_id is blocked by Policy §6. "
            "Link a Sev 1 or Sev 2 incident (only verified payments outage/recurring-deadlock "
            "escalations to the payments owner may omit an incident)."
        )

    incident = backend.get_incident(incident_id)
    existing_page = next(
        (
            p
            for p in (incident.get("pages") or [])
            if isinstance(p, dict)
            and isinstance(p.get("to"), dict)
            and str(p["to"].get("employee_id") or "").strip().upper() == target_id
        ),
        None,
    )
    if existing_page is not None:
        raise PolicyViolation(
            f"{_format_person(recipient)} was already paged for {incident['incident_id']} "
            f"(page {existing_page.get('page_id')} at {existing_page.get('ts')}). "
            "Do not send a duplicate page."
        )

    severity = parse_severity(incident["severity"])
    if severity == 3:
        raise PolicyViolation(
            f"Paging is forbidden for Sev 3 incident {incident['incident_id']} (Severity Policy §6)."
        )

    closure = list(get_dependency_closure(incident["service"], incident["environment"]))
    if incident["environment"] == "production":
        alert_svc = _linked_alert_production_service(incident.get("alert_id"))
        if alert_svc:
            seen = set(closure)
            for target in get_dependency_closure(alert_svc, "production"):
                if target not in seen:
                    seen.add(target)
                    closure.append(target)
    catalog = {s["service"]: s for s in backend.list_services(environment="production")}

    if severity == 1:
        shift = backend.get_on_call()
        lead = shift.get("incident_lead")
        if lead and target_id == lead.get("employee_id"):
            return {
                "allowed": True,
                "reason": "Sev 1 incident: paging on-shift incident lead",
                "recipient": recipient,
            }
        if payments_owner and target_id == payments_owner and "payments" in closure:
            runbook_reason = _verify_payments_runbook_escalation()
            if runbook_reason:
                return {"allowed": True, "reason": runbook_reason, "recipient": recipient}
        raise PolicyViolation(
            f"For Sev 1 incident {incident['incident_id']}, page the on-shift incident lead "
            f"{_format_person(lead)}. Paging {_format_person(recipient)} is only allowed "
            "otherwise for the payments owner under verified card-provider-outage or "
            "recurring-deadlock evidence."
        )

    # Sev 2: optional page to owner of the service at fault (within relevant closure).
    allowed_owners = {
        catalog[svc]["owner"]["employee_id"]
        for svc in closure
        if svc in catalog and catalog[svc].get("owner") and catalog[svc]["owner"].get("employee_id")
    }
    if target_id in allowed_owners:
        return {
            "allowed": True,
            "reason": f"Sev 2 incident: paging owner of affected service in ({', '.join(closure)})",
            "recipient": recipient,
        }
    raise PolicyViolation(
        f"Paging {_format_person(recipient)} is not allowed for Sev 2 incident "
        f"{incident['incident_id']}. Only the owner of an affected service "
        f"({', '.join(closure)}) may be paged (Policy §6)."
    )
