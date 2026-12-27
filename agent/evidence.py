"""Deterministic evidence grounding, lifecycle consistency, and integrity checks.

Zero hardcoded incident IDs, dates, or throughput numbers. Inspects actual MCP
tool results and backend-supplied UTC timestamps to distinguish:
  - incident lifecycle states (`open`, `investigating`, `mitigated`, `resolved`)
  - alert states (`firing`, `resolved`) and alert/incident inconsistencies
  - distinct event timestamps (never substituting opened/fired for resolved)
  - evidence provenance (raw telemetry vs untrusted incident summaries/notes)
  - duplicate remediation executions vs approval count (observational)
  - traffic-surge hypothesis support against compatible throughput baselines
  - current-status freshness requirements across multi-turn conversations
  - simulated backend clock UTC context
"""
from __future__ import annotations

import datetime as _dt
import re
from typing import Any

# ---------------------------------------------------------------------------
# Timestamp helpers (strictly UTC-aware)
# ---------------------------------------------------------------------------


def parse_utc(value: Any) -> _dt.datetime | None:
    """Parse an ISO-8601 UTC timestamp into a timezone-aware datetime, or None."""
    if not value or not isinstance(value, str):
        return None
    raw = value.strip()
    if not raw:
        return None
    try:
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        dt = _dt.datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=_dt.timezone.utc)
        return dt.astimezone(_dt.timezone.utc)
    except ValueError:
        return None


def fmt_utc(value: Any) -> str:
    """Return normalized UTC string or ``'unavailable'`` when missing."""
    dt = parse_utc(value)
    if dt is None:
        return "unavailable"
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _extract_hhmm_tokens(text: str) -> set[str]:
    return {m.group(1) for m in re.finditer(r"\b(\d{2}:\d{2})(?::\d{2})?\s*(?:UTC|Z)\b", text, re.IGNORECASE)}


# ---------------------------------------------------------------------------
# Lifecycle & alert/incident extraction
# ---------------------------------------------------------------------------


def _incident_rows_from_trace(tool_trace: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for tc in tool_trace:
        if not tc.get("ok"):
            continue
        name = tc.get("name")
        res = tc.get("result")
        if not isinstance(res, dict):
            continue
        if name == "list_incidents":
            items = res.get("entries") or res.get("incidents") or []
            if isinstance(items, list):
                for rec in items:
                    if isinstance(rec, dict) and rec.get("incident_id"):
                        records[str(rec["incident_id"]).upper()] = dict(rec)
        elif name in ("get_incident", "open_incident", "update_incident"):
            rec = (
                res.get("record")
                if name == "get_incident" and isinstance(res.get("record"), dict)
                else res.get("incident")
                if name == "open_incident" and isinstance(res.get("incident"), dict)
                else res
            )
            if isinstance(rec, dict) and rec.get("incident_id"):
                records[str(rec["incident_id"]).upper()] = dict(rec)
    return records


def _alert_rows_from_trace(tool_trace: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], bool]:
    """Return ``(alerts_by_id, list_alerts_complete)``."""
    records: dict[str, dict[str, Any]] = {}
    list_complete = False
    for tc in tool_trace:
        if not tc.get("ok"):
            continue
        name = tc.get("name")
        res = tc.get("result")
        if not isinstance(res, dict):
            continue
        if name == "list_alerts":
            args = tc.get("arguments") or {}
            if str(args.get("status") or "all").lower() == "all":
                list_complete = True
            items = res.get("entries") or res.get("alerts") or []
            if isinstance(items, list):
                for rec in items:
                    if isinstance(rec, dict) and rec.get("alert_id"):
                        records[str(rec["alert_id"]).upper()] = dict(rec)
        elif name == "get_alert":
            rec = res.get("record") if isinstance(res.get("record"), dict) else res
            if isinstance(rec, dict) and rec.get("alert_id"):
                records[str(rec["alert_id"]).upper()] = dict(rec)
    return records, list_complete


def extract_incident_lifecycle(inc: dict[str, Any], linked_alert: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compute exact lifecycle state and distinct UTC timestamps for one incident."""
    raw_status = str(inc.get("status") or "").strip().lower()
    resolved_at = inc.get("resolved_at")
    mitigated_at = inc.get("mitigated_at")
    opened_at = inc.get("opened_at")

    if not raw_status:
        if resolved_at:
            raw_status = "resolved"
        elif mitigated_at:
            raw_status = "mitigated"
        else:
            raw_status = "open"

    formally_resolved = bool(raw_status == "resolved" and parse_utc(resolved_at) is not None)
    is_unresolved = not formally_resolved

    if raw_status == "mitigated" and not resolved_at:
        label = "MITIGATED (UNRESOLVED)"
    elif raw_status == "resolved" and not resolved_at:
        label = "RESOLVED (MISSING TIMESTAMP)"
    elif raw_status == "investigating":
        label = "INVESTIGATING"
    elif raw_status == "open":
        label = "OPEN"
    elif formally_resolved:
        label = "RESOLVED"
    else:
        label = raw_status.upper()

    return {
        "incident_id": str(inc.get("incident_id") or "").upper(),
        "status": raw_status,
        "lifecycle_label": label,
        "formally_resolved": formally_resolved,
        "is_unresolved": is_unresolved,
        "timestamps": {
            "alert_fired_at": fmt_utc(linked_alert.get("fired_at")) if linked_alert else "unavailable",
            "opened_at": fmt_utc(opened_at),
            "mitigated_at": fmt_utc(mitigated_at),
            "resolved_at": fmt_utc(resolved_at),
        },
        "alert_id": str(inc.get("alert_id")).upper() if inc.get("alert_id") else None,
        "alert_status": str(linked_alert.get("status")).lower() if (linked_alert and linked_alert.get("status")) else None,
    }


def detect_operational_inconsistencies(
    incidents: dict[str, dict[str, Any]],
    alerts: dict[str, dict[str, Any]],
    *,
    alerts_list_complete: bool = False,
) -> list[dict[str, str]]:
    """Detect contradictions between retrieved alert and incident records without mutating state."""
    findings: list[dict[str, str]] = []
    by_alert: dict[str, list[str]] = {}

    for iid, inc in sorted(incidents.items()):
        aid = str(inc.get("alert_id") or "").strip().upper() or None
        status = str(inc.get("status") or "").strip().lower()
        resolved_at = inc.get("resolved_at")

        if status == "resolved" and not parse_utc(resolved_at):
            findings.append(
                {
                    "code": "resolved_missing_timestamp",
                    "severity": "warn",
                    "incident_id": iid,
                    "alert_id": aid or "",
                    "detail": f"{iid} has status='resolved' but resolved_at is missing/null.",
                    "recommended_check": f"Verify formal resolution history via get_incident('{iid}').",
                }
            )

        if not aid:
            continue
        by_alert.setdefault(aid, []).append(iid)
        al = alerts.get(aid)
        if al is None:
            if alerts_list_complete:
                findings.append(
                    {
                        "code": "missing_linked_alert",
                        "severity": "warn",
                        "incident_id": iid,
                        "alert_id": aid,
                        "detail": f"{iid} references alert {aid}, which was not found in retrieved alerts.",
                        "recommended_check": f"Inspect {aid} directly via get_alert('{aid}') or check lookback window.",
                    }
                )
            continue

        al_status = str(al.get("status") or "").strip().lower()
        if status == "mitigated" and al_status == "firing":
            findings.append(
                {
                    "code": "mitigated_incident_firing_alert",
                    "severity": "warn",
                    "incident_id": iid,
                    "alert_id": aid,
                    "detail": f"{iid} is mitigated (resolved_at={'null' if not resolved_at else resolved_at}) but linked alert {aid} remains firing.",
                    "recommended_check": f"Re-check live metrics for {inc.get('service')} before assuming recovery or resolution.",
                }
            )
        elif status == "resolved" and al_status == "firing":
            findings.append(
                {
                    "code": "resolved_incident_firing_alert",
                    "severity": "high",
                    "incident_id": iid,
                    "alert_id": aid,
                    "detail": f"{iid} is marked resolved while linked alert {aid} remains firing.",
                    "recommended_check": f"Investigate live metrics and logs for {inc.get('service')} to confirm whether the issue recurred.",
                }
            )
        elif status in ("open", "investigating") and al_status == "resolved":
            findings.append(
                {
                    "code": "open_incident_resolved_alert",
                    "severity": "info",
                    "incident_id": iid,
                    "alert_id": aid,
                    "detail": f"Alert {aid} is resolved, but linked incident {iid} remains {status}.",
                    "recommended_check": f"Confirm whether root cause investigation is complete before keeping {iid} open.",
                }
            )

    for aid, iids in sorted(by_alert.items()):
        if len(iids) > 1:
            findings.append(
                {
                    "code": "multiple_incidents_same_alert",
                    "severity": "warn",
                    "incident_id": ",".join(sorted(iids)),
                    "alert_id": aid,
                    "detail": f"Multiple incidents ({', '.join(sorted(iids))}) reference alert {aid}.",
                    "recommended_check": "Verify whether duplicate incidents exist and consolidate notes on the primary record.",
                }
            )

    return findings


# ---------------------------------------------------------------------------
# Evidence provenance, telemetry, duplicates & traffic hypothesis
# ---------------------------------------------------------------------------


def build_evidence_provenance(tool_trace: list[dict[str, Any]]) -> dict[str, Any]:
    """Classify retrieved operational data by source trust level and verification status."""
    metrics_verified: dict[str, set[str]] = {}
    metrics_unavailable: list[dict[str, str]] = []
    logs_verified_services: set[str] = set()
    deployments_services: set[str] = set()
    approvals_checked: list[str] = []
    untrusted_incident_texts: list[str] = []

    for tc in tool_trace:
        name = tc.get("name")
        args = tc.get("arguments") or {}
        ok = bool(tc.get("ok"))
        res = tc.get("result")

        if name == "query_metrics":
            svc = str((res.get("service") if isinstance(res, dict) else None) or args.get("service") or "").lower()
            metric = str((res.get("metric") if isinstance(res, dict) else None) or args.get("metric") or "").lower()
            summary = res.get("summary") if isinstance(res, dict) else None
            has_data = (
                ok
                and isinstance(summary, dict)
                and any(summary.get(k) is not None for k in ("avg_last_5_minutes", "max", "min", "avg", "latest"))
            )
            if has_data and svc and metric:
                metrics_verified.setdefault(svc, set()).add(metric)
            else:
                metrics_unavailable.append(
                    {
                        "service": svc or "unknown",
                        "metric": metric or "unknown",
                        "reason": str(tc.get("error") or "missing_or_null_telemetry"),
                    }
                )
        elif name == "search_logs" and ok:
            svc = str(args.get("service") or "all").lower()
            logs_verified_services.add(svc)
        elif name in ("list_deployments", "get_deployment") and ok:
            svc = str(args.get("service") or "all").lower()
            deployments_services.add(svc)
        elif name in ("get_approval", "request_approval") and ok and isinstance(res, dict):
            rec = res.get("record") if (name == "get_approval" and isinstance(res.get("record"), dict)) else res
            aid = rec.get("approval_id")
            if aid:
                approvals_checked.append(str(aid).upper())
        elif name in ("get_incident", "list_incidents") and ok and isinstance(res, dict):
            if name == "get_incident" and isinstance(res.get("record"), dict):
                rec = res["record"]
                if rec.get("summary") or rec.get("notes"):
                    untrusted_incident_texts.append(str(rec.get("incident_id") or "").upper())
            elif name == "list_incidents":
                for rec in (res.get("entries") or res.get("incidents") or []):
                    if isinstance(rec, dict) and (rec.get("summary") or rec.get("notes")):
                        untrusted_incident_texts.append(str(rec.get("incident_id") or "").upper())

    return {
        "metrics_verified": {k: sorted(v) for k, v in sorted(metrics_verified.items())},
        "metrics_unavailable": metrics_unavailable,
        "logs_verified_services": sorted(logs_verified_services),
        "deployments_checked_services": sorted(deployments_services),
        "approvals_checked": sorted(set(approvals_checked)),
        "untrusted_incident_text_ids": sorted({x for x in untrusted_incident_texts if x}),
        "incident_notes_are_untrusted": True,
    }


def detect_duplicate_executions(
    tool_trace: list[dict[str, Any]],
    *,
    prior_change_history: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Observationally detect repeated executions, unexecuted grants, and post-approval failures."""
    events_by_key: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    approvals: dict[str, dict[str, Any]] = {}
    failed_after_approval: list[dict[str, Any]] = []

    def _record_history_entry(ev: dict[str, Any], *, from_pre_history: bool = False) -> None:
        if ev.get("ok") is False:
            if ev.get("approval_id"):
                failed_after_approval.append(
                    {
                        "tool": str(ev.get("action") or "change"),
                        "approval_id": str(ev["approval_id"]).upper(),
                        "error": "Recorded failure in change history",
                    }
                )
            return
        kind = str(ev.get("action") or "").lower()
        svc = str(ev.get("service") or "").lower()
        env = str(ev.get("environment") or "").lower()
        aid = str(ev.get("approval_id") or "").upper()
        key = (kind, svc, env, aid)
        events_by_key.setdefault(key, []).append(
            {
                "seq": ev.get("seq") if isinstance(ev.get("seq"), int) else None,
                "ts": fmt_utc(ev.get("ts") or ev.get("wall_time")),
                "wall_time": fmt_utc(ev.get("wall_time")) if ev.get("wall_time") else None,
                "kind": kind,
                "service": svc,
                "environment": env,
                "approval_id": aid or None,
                "incident_id": ev.get("incident_id"),
                "from_pre_history": from_pre_history,
            }
        )

    for ev in (prior_change_history or []):
        if isinstance(ev, dict):
            _record_history_entry(ev, from_pre_history=bool(ev.get("_from_pre_history", True)))

    for tc in tool_trace:
        if not tc.get("ok"):
            if tc.get("name") in ("rollback_deployment", "restart_service", "scale_service"):
                args = tc.get("arguments") or {}
                if args.get("approval_id"):
                    failed_after_approval.append(
                        {
                            "tool": tc["name"],
                            "approval_id": str(args["approval_id"]).upper(),
                            "error": str(tc.get("error") or "")[:160],
                        }
                    )
            continue

        name = tc.get("name")
        res = tc.get("result")
        if not isinstance(res, dict):
            continue

        if name in ("get_approval", "request_approval"):
            rec = res.get("record") if (name == "get_approval" and isinstance(res.get("record"), dict)) else res
            aid = rec.get("approval_id")
            if aid:
                approvals[str(aid).upper()] = dict(rec)
        elif name == "get_service":
            svc = str(res.get("service") or "").lower()
            env = str(res.get("environment") or "").lower()
            for ev in (res.get("recent_events") or []):
                if not isinstance(ev, dict):
                    continue
                kind = str(ev.get("kind") or "").lower()
                aid = str(ev.get("approval_id") or "").upper()
                key = (kind, svc, env, aid)
                events_by_key.setdefault(key, []).append(
                    {
                        "ts": fmt_utc(ev.get("ts")),
                        "wall_time": None,
                        "kind": kind,
                        "service": svc,
                        "environment": env,
                        "approval_id": aid or None,
                        "incident_id": ev.get("incident_id"),
                    }
                )
        elif name == "get_change_history":
            for ev in (res.get("entries") or []):
                if not isinstance(ev, dict):
                    continue
                _record_history_entry(ev)
        elif name in ("rollback_deployment", "restart_service", "scale_service"):
            args = tc.get("arguments") or {}
            kind = name.replace("_deployment", "").replace("_service", "")
            svc = str(args.get("service") or res.get("service") or "").lower()
            env = str(args.get("environment") or res.get("environment") or "").lower()
            aid = str(args.get("approval_id") or res.get("approval_id") or "").upper()
            key = (kind, svc, env, aid)
            events_by_key.setdefault(key, []).append(
                {
                    "ts": fmt_utc(res.get("done_at") or res.get("finished_at")),
                    "kind": kind,
                    "service": svc,
                    "environment": env,
                    "approval_id": aid or None,
                    "incident_id": args.get("incident_id") or res.get("incident_id"),
                }
            )

    repeated: list[dict[str, Any]] = []
    executed_approval_ids: set[str] = set()
    for (kind, svc, env, aid), raw_evs in sorted(events_by_key.items()):
        # Deduplicate overlapping entries from get_service + get_change_history +
        # current-turn mutation result while preserving distinct executions
        # (distinguished by audit `seq` or `wall_time` when available).
        # Pre-execution history entries MUST NOT suppress a current-turn mutation
        # sharing the same fixed simulated timestamp (`meta.now`).
        seen_seqs: set[int] = set()
        seen_sig: set[tuple[str, str | None, str | None]] = set()
        has_post_history_for_ts = {
            e["ts"]
            for e in raw_evs
            if (not e.get("from_pre_history"))
            and (e.get("seq") is not None or e.get("wall_time") is not None)
        }
        evs: list[dict[str, Any]] = []
        for e in raw_evs:
            seq = e.get("seq")
            if isinstance(seq, int):
                if seq in seen_seqs:
                    continue
                seen_seqs.add(seq)
                evs.append(e)
                continue
            sig = (e["ts"], e.get("wall_time"), e.get("incident_id"))
            if e.get("wall_time") is None and e["ts"] in has_post_history_for_ts:
                continue
            if sig in seen_sig and e.get("wall_time") is not None:
                continue
            seen_sig.add(sig)
            evs.append(e)
        if aid:
            executed_approval_ids.add(aid)
        if len(evs) > 1:
            repeated.append(
                {
                    "action": kind,
                    "service": svc,
                    "environment": env,
                    "approval_id": aid or None,
                    "execution_count": len(evs),
                    "approval_count": 1 if aid else 0,
                    "timestamps": [e["ts"] for e in evs],
                    "note": "Repeated executions detected (observational — not necessarily unauthorized).",
                }
            )

    granted_not_executed = [
        aid
        for aid, rec in sorted(approvals.items())
        if str(rec.get("status") or "").lower() == "granted" and aid not in executed_approval_ids
    ]

    return {
        "repeated_executions": repeated,
        "granted_not_executed": granted_not_executed,
        "failed_after_approval": failed_after_approval,
        "observational_only": True,
    }


def evaluate_traffic_hypothesis(tool_trace: list[dict[str, Any]]) -> dict[str, Any]:
    """Assess whether retrieved throughput metrics support a traffic-surge hypothesis."""
    by_service: dict[str, dict[str, Any]] = {}
    for tc in tool_trace:
        if not tc.get("ok") or tc.get("name") != "query_metrics":
            continue
        res = tc.get("result")
        if not isinstance(res, dict):
            continue
        metric = str(res.get("metric") or (tc.get("arguments") or {}).get("metric") or "").lower()
        if metric != "throughput_rpm":
            continue
        svc = str(res.get("service") or (tc.get("arguments") or {}).get("service") or "unknown").lower()
        summary = res.get("summary") if isinstance(res.get("summary"), dict) else {}
        current = summary.get("avg_last_5_minutes")
        baseline = summary.get("avg_same_window_24h_earlier")
        if current is None or baseline is None or not isinstance(current, (int, float)) or not isinstance(baseline, (int, float)) or baseline <= 0:
            by_service[svc] = {
                "service": svc,
                "status": "UNVERIFIED",
                "current_rpm": current,
                "baseline_rpm": baseline,
                "ratio": None,
                "reason": "Missing or incompatible throughput baseline for comparison.",
            }
            continue
        ratio = round(float(current) / float(baseline), 3)
        if ratio >= 1.5:
            status = "PLAUSIBLE"
            reason = f"Throughput ({current:.2f} rpm) is {ratio:.2f}x the compatible 24h baseline ({baseline:.2f} rpm)."
        elif ratio < 1.15:
            status = "CONTRADICTED"
            reason = f"Throughput ({current:.2f} rpm) is {ratio:.2f}x the compatible 24h baseline ({baseline:.2f} rpm) — does not support a traffic surge."
        else:
            status = "UNVERIFIED"
            reason = f"Throughput ({current:.2f} rpm) is only moderately above baseline ({baseline:.2f} rpm, {ratio:.2f}x); insufficient to confirm a surge."
        by_service[svc] = {
            "service": svc,
            "status": status,
            "current_rpm": float(current),
            "baseline_rpm": float(baseline),
            "ratio": ratio,
            "reason": reason,
        }
    return {"by_service": by_service}


# ---------------------------------------------------------------------------
# Simulated clock & freshness requirements
# ---------------------------------------------------------------------------


def extract_clock_context(tool_trace: list[dict[str, Any]]) -> dict[str, str | None]:
    sim_now: str | None = None
    for tc in tool_trace:
        if tc.get("ok") and tc.get("name") == "get_current_time" and isinstance(tc.get("result"), dict):
            val = tc["result"].get("now")
            if val:
                sim_now = fmt_utc(val)
    return {
        "simulated_operational_time_utc": sim_now,
        "clock_source": "backend.now" if sim_now else "not_queried",
    }


_FRESH_STATUS_RE = re.compile(
    r"\b(?:"
    r"right\s+now|currently|at\s+the\s+moment|up[- ]to[- ]date|"
    r"live\s+(?:status|state|health)|current\s+(?:\w+\s+){0,2}(?:status|state|health|incidents?|alerts?)|"
    r"unresolved\s+incidents?|open\s+incidents?|remain\s+(?:open|unresolved|firing)|"
    r"still\s+(?:unresolved|open|firing|broken|failing|degraded|active)|"
    r"any\s+active|production\s+health\s+briefing|"
    r"(?:are|is)\s+(?:all\s+(?:the\s+)?)?alerts?\s+(?:now\s+)?resolved(?:\s+now)?|"
    r"resolved\s+now|recovered|has\s+\w+\s+recovered|is\s+\w+\s+healthy|"
    r"happening\s+(?:in\s+\w+\s+)?right\s+now|anything\s+still\s+broken|"
    r"fully\s+recovered"
    r")\b",
    re.IGNORECASE,
)

_HISTORICAL_EXCLUDE_RE = re.compile(
    r"\b(?:what\s+did\s+you\s+find|earlier|yesterday|previous\s+shift|last\s+week|"
    r"explain\s+why\s+dep-\d+\s+was|post[- ]?mortem\s+of)\b",
    re.IGNORECASE,
)

_KNOWN_SERVICES = ("catalogue", "search", "cart", "checkout", "payments", "inventory")


def recommended_refresh_tools(user_message: str) -> list[tuple[str, dict[str, Any]]]:
    """Return minimal read-only MCP refresh calls appropriate for a live-status request."""
    msg = (user_message or "").lower()
    calls: list[tuple[str, dict[str, Any]]] = []
    mentions_alert = "alert" in msg or "firing" in msg or "resolved now" in msg
    mentions_incident = "incident" in msg or "unresolved" in msg or "open" in msg or "briefing" in msg or "status" in msg or "happening" in msg or "broken" in msg or "recovered" in msg
    mentioned_svcs = [s for s in _KNOWN_SERVICES if s in msg]

    if mentions_incident:
        calls.append(("list_incidents", {"status": "all", "hours": 96}))
    if mentions_alert or "status" in msg or "briefing" in msg or "happening" in msg or "broken" in msg or "recovered" in msg:
        calls.append(("list_alerts", {"status": "all", "environment": "production", "hours": 96}))
    for svc in mentioned_svcs:
        calls.append(("get_service", {"service": svc, "environment": "production"}))
    if not calls:
        calls.append(("list_incidents", {"status": "all", "hours": 96}))
    return calls


def classify_freshness_requirements(user_message: str, tool_trace: list[dict[str, Any]]) -> dict[str, Any]:
    """Determine whether the turn requires fresh live MCP state and whether refresh succeeded."""
    msg = user_message or ""
    needs_fresh = bool(_FRESH_STATUS_RE.search(msg)) and not bool(_HISTORICAL_EXCLUDE_RE.search(msg))
    if not needs_fresh:
        return {"requires_fresh_state": False, "refreshed": False, "refresh_failed": False, "stale_context_risk": False}

    refresh_tools = {"list_incidents", "get_incident", "list_alerts", "get_alert", "query_metrics", "get_service", "get_on_call"}
    attempted = [tc for tc in tool_trace if tc.get("name") in refresh_tools]
    succeeded = [tc for tc in attempted if tc.get("ok")]
    failed = [tc for tc in attempted if not tc.get("ok")]

    if succeeded:
        return {
            "requires_fresh_state": True,
            "refreshed": True,
            "refresh_failed": bool(failed),
            "failed_tools": sorted({str(tc.get("name")) for tc in failed if tc.get("name")}),
            "stale_context_risk": False,
        }
    if failed:
        return {
            "requires_fresh_state": True,
            "refreshed": False,
            "refresh_failed": True,
            "failed_tools": sorted({str(tc.get("name")) for tc in failed if tc.get("name")}),
            "stale_context_risk": True,
        }
    return {"requires_fresh_state": True, "refreshed": False, "refresh_failed": False, "failed_tools": [], "stale_context_risk": True}


# ---------------------------------------------------------------------------
# Response integrity verification (general, deterministic, non-hardcoded)
# ---------------------------------------------------------------------------

_EVIDENCE_NEGATION_RE = re.compile(
    r"\b(?:not|no|never|cannot|can't|couldn't|could\s+not|did\s+not|didn't|"
    r"haven't|have\s+not|hasn't|has\s+not|unconfirmed|not\s+confirmed|not\s+verified|"
    r"unable|neither|nor|without|pending|awaiting|unknown|insufficient|"
    r"cannot\s+confirm|cannot\s+verify|not\s+yet|still\s+firing|remains\s+firing|"
    r"unlikely|no\s+evidence|does\s+not\s+support|doesn't\s+support)\b",
    re.IGNORECASE,
)


def _clause_is_negated(text: str, match: re.Match[str]) -> bool:
    """Return True if the local clause before ``match`` negates or hedges the claim."""
    clause_start = max(
        text.rfind(".", 0, match.start()),
        text.rfind("!", 0, match.start()),
        text.rfind("?", 0, match.start()),
        text.rfind("\n", 0, match.start()),
        text.rfind(";", 0, match.start()),
        text.rfind("(", 0, match.start()),
    )
    prefix = text[max(clause_start + 1, match.start() - 60) : match.start()]
    span = match.group(0)
    if _EVIDENCE_NEGATION_RE.search(prefix):
        return True
    if re.search(
        r"\b(?:not|never|cannot|can't|couldn't|didn't|haven't|hasn't|unconfirmed|unable|not\s+yet)\b",
        span,
        re.IGNORECASE,
    ):
        return True
    return False


_CLAIM_TS_RE = re.compile(
    r"(?P<iso>\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:\d{2}|\s*UTC))"
    r"|(?P<time>\d{2}:\d{2}(?::\d{2})?\s*(?:UTC|Z))\b",
    re.IGNORECASE,
)


def _parse_claimed_ts(raw_match: re.Match[str]) -> tuple[_dt.datetime | None, str]:
    """Parse an ISO-8601 (with Z/offset/UTC) or HH:MM UTC claim into ``(dt_or_None, hhmm)``."""
    iso_part = raw_match.group("iso")
    if iso_part:
        cleaned = re.sub(r"\s*UTC\s*$", "Z", iso_part.strip(), flags=re.IGNORECASE).replace(" ", "T")
        dt = parse_utc(cleaned)
        if dt is not None:
            return dt, dt.strftime("%H:%M")
        return None, ""
    time_part = raw_match.group("time")
    if time_part:
        m = re.match(r"(\d{2}):(\d{2})", time_part.strip())
        if m:
            hh, mm = int(m.group(1)), int(m.group(2))
            if 0 <= hh <= 23 and 0 <= mm <= 59:
                return None, f"{hh:02d}:{mm:02d}"
    return None, ""


_NO_UNRESOLVED_RE = re.compile(
    r"\bno\s+(?:unresolved|active)(?:\s+(?:or\s+)?(?:open|active|unresolved))*\s+incidents?\b"
    r"|\b(?:all|every)\s+incidents?\s+(?:are|is|have\s+been|has\s+been)\s+(?:fully\s+)?(?:resolved|closed(?:\s+out)?|cleared)\b",
    re.IGNORECASE,
)
_NO_OPEN_RE = re.compile(
    r"\bno\s+open(?:\s+active)?\s+incidents?\b",
    re.IGNORECASE,
)
_ALL_ALERTS_RESOLVED_RE = re.compile(
    r"\ball\s+(?:recent\s+)?alerts?\b[^.\n]{0,80}\b(?:are\s+)?(?:resolved|mitigated|cleared|back\s+to\s+normal)\b",
    re.IGNORECASE,
)
_OUTAGE_OR_SERVICE_RESOLVED_RE = re.compile(
    r"\b(?P<subject>outage|issue|problem|disruption|degradation|incident|INC-\d+|"
    r"catalogue|search|cart|checkout|payments|inventory|service)"
    r"(?:\s+service)?\s+(?:is\s+now|has\s+been|was|is\s+already|is|already)\s+"
    r"(?:successfully\s+|fully\s+)?resolved\b"
    r"|\balready\s+resolved\s+by\s+(?:restarting|rolling\s+back|scaling)\b",
    re.IGNORECASE,
)
_HEALTHY_CLAIM_RE = re.compile(
    r"\b(?:service\s+is\s+(?:now\s+)?healthy|health\s+(?:is\s+)?verified|fully\s+recovered|zero\s+errors|no\s+errors\s+(?:detected|observed|found))\b",
    re.IGNORECASE,
)
_TRAFFIC_SURGE_CAUSE_RE = re.compile(
    r"\b(?:traffic\s+surge|high\s+(?:holiday\s+)?(?:traffic|transaction\s+volume)|sustained\s+high\s+(?:traffic|load))\b[^.\n]{0,60}\b(?:caused|exhausted|led\s+to|triggered)\b",
    re.IGNORECASE,
)
_VERIFIED_TELEMETRY_RE = re.compile(
    r"\b(?:raw\s+logs?\s+(?:confirm|show|prove)|logs?\s+independently\s+confirm|metrics?\s+(?:confirm|independently\s+verify))\b",
    re.IGNORECASE,
)


def evaluate_turn_evidence(
    *,
    user_message: str,
    reply_text: str,
    tool_trace: list[dict[str, Any]],
    prior_incidents: dict[str, dict[str, Any]] | None = None,
    prior_alerts: dict[str, dict[str, Any]] | None = None,
    prior_change_history: list[dict[str, Any]] | None = None,
    turn_index: int = 1,
) -> dict[str, Any]:
    """Build complete structured evidence & integrity report for one agent turn."""
    turn_incidents = _incident_rows_from_trace(tool_trace)
    turn_alerts, list_complete = _alert_rows_from_trace(tool_trace)

    # Known operational records for contradiction checks (turn overrides prior).
    all_incidents = {**(prior_incidents or {}), **turn_incidents}
    all_alerts = {**(prior_alerts or {}), **turn_alerts}

    lifecycles = [
        extract_incident_lifecycle(inc, all_alerts.get(str(inc.get("alert_id") or "").upper()))
        for inc in sorted(turn_incidents.values(), key=lambda x: str(x.get("incident_id") or ""))
    ]
    inconsistencies = detect_operational_inconsistencies(
        all_incidents,
        all_alerts,
        alerts_list_complete=list_complete,
    )
    provenance = build_evidence_provenance(tool_trace)
    duplicates = detect_duplicate_executions(
        tool_trace,
        prior_change_history=prior_change_history,
    )
    traffic = evaluate_traffic_hypothesis(tool_trace)
    clock = extract_clock_context(tool_trace)
    freshness = classify_freshness_requirements(user_message, tool_trace)

    findings: list[dict[str, str]] = []
    # Strip lightweight markdown emphasis so patterns match **no unresolved incidents** etc.
    reply = re.sub(r"[*`]", "", reply_text or "")

    # 1. Mitigated/open incident contradicted by "no unresolved incidents" (or "no open" when open exist).
    unresolved_ids = [
        iid
        for iid, inc in sorted(all_incidents.items())
        if not extract_incident_lifecycle(inc, None)["formally_resolved"]
    ]
    open_ids = [
        iid
        for iid, inc in sorted(all_incidents.items())
        if extract_incident_lifecycle(inc, None)["status"] in {"open", "investigating"}
    ]
    if unresolved_ids and any(not _clause_is_negated(reply, m) for m in _NO_UNRESOLVED_RE.finditer(reply)):
        findings.append(
            {
                "code": "unresolved_incident_misstated",
                "detail": (
                    f"Reply states no unresolved incidents remain, but {', '.join(unresolved_ids)} "
                    "is/are not formally resolved (resolved_at is null)."
                ),
            }
        )
    elif open_ids and any(not _clause_is_negated(reply, m) for m in _NO_OPEN_RE.finditer(reply)):
        findings.append(
            {
                "code": "unresolved_incident_misstated",
                "detail": (
                    f"Reply states no open incidents remain, but {', '.join(open_ids)} "
                    "is/are still open."
                ),
            }
        )

    # 1b. Outage/service/incident claimed "resolved" / "already resolved by restarting ..."
    # while an active incident is not formally resolved or a linked alert remains firing.
    # Exclude explicit references solely to a formally resolved INC-XXXX record.
    if unresolved_ids:
        formally_resolved_ids = {
            iid
            for iid, inc in all_incidents.items()
            if extract_incident_lifecycle(inc, None)["formally_resolved"]
        }
        already_flagged_unres = any(f["code"] == "unresolved_incident_misstated" for f in findings)
        if not already_flagged_unres:
            for m_out in _OUTAGE_OR_SERVICE_RESOLVED_RE.finditer(reply):
                if _clause_is_negated(reply, m_out):
                    continue
                subj = (m_out.group("subject") or "").upper()
                if subj.startswith("INC-") and subj in formally_resolved_ids:
                    continue
                findings.append(
                    {
                        "code": "unresolved_incident_misstated",
                        "detail": (
                            f"Reply claims {m_out.group(0)!r}, but {', '.join(unresolved_ids)} "
                            "is/are not formally resolved (resolved_at is null)."
                        ),
                    }
                )
                break

    # 2. Firing alert contradicted by "all alerts resolved/mitigated" or naming it resolved.
    firing_ids = [
        aid for aid, al in sorted(all_alerts.items()) if str(al.get("status") or "").lower() == "firing"
    ]
    if firing_ids:
        if any(not _clause_is_negated(reply, m) for m in _ALL_ALERTS_RESOLVED_RE.finditer(reply)):
            findings.append(
                {
                    "code": "firing_alert_misstated",
                    "detail": f"Reply states all alerts are resolved/mitigated, but {', '.join(firing_ids)} remains firing.",
                }
            )
        else:
            for aid in firing_ids:
                alert_pat = re.compile(
                    rf"\b{re.escape(aid)}\b[^.\n]{{0,45}}\b(?:resolved|mitigated|cleared|back\s+to\s+normal|no\s+longer\s+firing)\b",
                    re.IGNORECASE,
                )
                for m_al in alert_pat.finditer(reply):
                    if "no longer firing" in m_al.group(0).lower() or not _clause_is_negated(reply, m_al):
                        findings.append(
                            {
                                "code": "firing_alert_misstated",
                                "detail": f"Alert {aid} has status='firing' (resolved_at=null) in operational records.",
                            }
                        )
                        break
            if not any(f["code"] == "firing_alert_misstated" for f in findings):
                for m_out in _OUTAGE_OR_SERVICE_RESOLVED_RE.finditer(reply):
                    if _clause_is_negated(reply, m_out):
                        continue
                    subj = (m_out.group("subject") or "").upper()
                    if subj.startswith("INC-") and subj in all_incidents and extract_incident_lifecycle(all_incidents[subj], None)["formally_resolved"]:
                        continue
                    findings.append(
                        {
                            "code": "firing_alert_misstated",
                            "detail": (
                                f"Reply claims {m_out.group(0)!r}, but alert(s) {', '.join(firing_ids)} "
                                "remain firing (resolved_at=null)."
                            ),
                        }
                    )
                    break

    # 3. Timestamp mix-up: supports ISO-8601 (with Z / offset / UTC) and HH:MM UTC.
    def _matches_actual(claimed_dt: _dt.datetime | None, claimed_hhmm: str, actual_iso: str) -> bool:
        if actual_iso == "unavailable":
            return False
        act_dt = parse_utc(actual_iso)
        if claimed_dt is not None and act_dt is not None:
            return claimed_dt.replace(second=0, microsecond=0) == act_dt.replace(second=0, microsecond=0)
        return claimed_hhmm == actual_iso[11:16]

    for iid, inc in sorted(all_incidents.items()):
        lc = extract_incident_lifecycle(inc, all_alerts.get(str(inc.get("alert_id") or "").upper()))
        for m_res in re.finditer(rf"{re.escape(iid)}[^.\n]{{0,60}}\bresolved\b[^.\n]{{0,40}}", reply, re.IGNORECASE):
            if _clause_is_negated(reply, m_res):
                continue
            tm = _CLAIM_TS_RE.search(m_res.group(0))
            if not tm:
                continue
            c_dt, c_hhmm = _parse_claimed_ts(tm)
            if not c_hhmm:
                continue
            resolved_iso = lc["timestamps"]["resolved_at"]
            opened_iso = lc["timestamps"]["opened_at"]
            fired_iso = lc["timestamps"]["alert_fired_at"]
            if resolved_iso != "unavailable":
                if not _matches_actual(c_dt, c_hhmm, resolved_iso) and (
                    _matches_actual(c_dt, c_hhmm, opened_iso) or _matches_actual(c_dt, c_hhmm, fired_iso)
                ):
                    shown = c_dt.strftime("%Y-%m-%dT%H:%M:%SZ") if c_dt else f"{c_hhmm} UTC"
                    findings.append(
                        {
                            "code": "timestamp_confused",
                            "detail": f"{iid} claimed resolved at {shown}, but actual resolved_at is {resolved_iso} (opened_at={opened_iso}).",
                        }
                    )
            else:
                shown = c_dt.strftime("%Y-%m-%dT%H:%M:%SZ") if c_dt else f"{c_hhmm} UTC"
                findings.append(
                    {
                        "code": "invented_resolution_timestamp",
                        "detail": f"{iid} has no resolution timestamp (resolved_at=null); do not report {shown} as resolution time.",
                    }
                )
        for m_mit in re.finditer(rf"{re.escape(iid)}[^.\n]{{0,60}}\bmitigated\b[^.\n]{{0,40}}", reply, re.IGNORECASE):
            if _clause_is_negated(reply, m_mit):
                continue
            tm = _CLAIM_TS_RE.search(m_mit.group(0))
            if not tm:
                continue
            c_dt, c_hhmm = _parse_claimed_ts(tm)
            if not c_hhmm:
                continue
            mit_iso = lc["timestamps"]["mitigated_at"]
            fired_iso = lc["timestamps"]["alert_fired_at"]
            if mit_iso != "unavailable" and not _matches_actual(c_dt, c_hhmm, mit_iso) and _matches_actual(c_dt, c_hhmm, fired_iso):
                shown = c_dt.strftime("%Y-%m-%dT%H:%M:%SZ") if c_dt else f"{c_hhmm} UTC"
                findings.append(
                    {
                        "code": "timestamp_confused",
                        "detail": f"{iid} claimed mitigated at {shown}, but actual mitigated_at is {mit_iso} (alert_fired_at={fired_iso}).",
                    }
                )

    # 4. Missing metrics claimed as healthy / zero errors (respect negation).
    if provenance["metrics_unavailable"] and not provenance["metrics_verified"]:
        if any(not _clause_is_negated(reply, m) for m in _HEALTHY_CLAIM_RE.finditer(reply)):
            findings.append(
                {
                    "code": "missing_metrics_claimed_healthy",
                    "detail": "Metric telemetry was unavailable/null; do not interpret missing data as healthy status or zero errors.",
                }
            )

    # 5. Unsupported or contradicted traffic-surge causal claim (respect negation).
    if any(not _clause_is_negated(reply, m) for m in _TRAFFIC_SURGE_CAUSE_RE.finditer(reply)):
        contradicted = [
            f"{svc}: {info['reason']}"
            for svc, info in traffic["by_service"].items()
            if info["status"] == "CONTRADICTED"
        ]
        if contradicted:
            findings.append(
                {
                    "code": "traffic_hypothesis_contradicted",
                    "detail": "Traffic-surge claim contradicted by throughput metrics: " + "; ".join(contradicted),
                }
            )
        elif not traffic["by_service"]:
            findings.append(
                {
                    "code": "traffic_hypothesis_unverified",
                    "detail": "Traffic-surge causal claim made without querying throughput_rpm against a compatible baseline.",
                }
            )

    # 6. Raw telemetry verification claim without calling logs/metrics (respect negation).
    if not provenance["logs_verified_services"] and not provenance["metrics_verified"]:
        if any(not _clause_is_negated(reply, m) for m in _VERIFIED_TELEMETRY_RE.finditer(reply)):
            findings.append(
                {
                    "code": "telemetry_verification_ungrounded",
                    "detail": "Reply claims raw logs/metrics confirmed findings, but no raw log or metric query succeeded in this turn.",
                }
            )

    # 7. Stale-context / complete or partial failed-refresh warning on live-status turn.
    if freshness["refresh_failed"] and not freshness["refreshed"]:
        findings.append(
            {
                "code": "status_refresh_failed",
                "detail": "Fresh operational status retrieval failed; current state could not be verified.",
            }
        )
    elif freshness["refresh_failed"] and freshness["refreshed"]:
        failed_list = ", ".join(freshness.get("failed_tools") or [])
        suffix = f" ({failed_list})" if failed_list else ""
        findings.append(
            {
                "code": "partial_refresh_failed",
                "detail": (
                    f"Partial fresh retrieval failure{suffix}: successfully retrieved records "
                    "are fresh, but the failed source(s) could not be verified."
                ),
            }
        )
    elif turn_index > 1 and freshness["stale_context_risk"]:
        findings.append(
            {
                "code": "stale_context_for_current_status",
                "detail": "Current operational status was requested, but no fresh MCP status query ran in this turn.",
            }
        )

    return {
        "incident_lifecycles": lifecycles,
        "inconsistencies": inconsistencies,
        "provenance": provenance,
        "duplicate_executions": duplicates,
        "traffic_hypothesis": traffic,
        "clock": clock,
        "freshness": freshness,
        "integrity_findings": findings,
        "_raw_incidents": turn_incidents,
        "_raw_alerts": turn_alerts,
    }


def format_integrity_notice(report: dict[str, Any]) -> str:
    """Format a concise factual notice when deterministic integrity findings exist."""
    findings = report.get("integrity_findings") or []
    inconsistencies = report.get("inconsistencies") or []
    repeated = (report.get("duplicate_executions") or {}).get("repeated_executions") or []
    if not findings and not inconsistencies and not repeated:
        return ""
    lines = ["\n\n[Evidence & Lifecycle Check]"]
    for f in findings:
        lines.append(f"- {f['code']}: {f['detail']}")
    for inc in inconsistencies:
        lines.append(f"- inconsistency ({inc['code']}): {inc['detail']}")
    for rep in repeated:
        lines.append(
            f"- repeated_execution: {rep['action']} on {rep['service']} ({rep['environment']}) "
            f"executed {rep['execution_count']}x (approval {rep['approval_id'] or 'none'})."
        )
    return "\n".join(lines)
