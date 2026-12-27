"""Structured per-session memory with provenance, isolation, and lifecycle tracking.

Keeps operational facts cleanly separated from the raw LLM conversation transcript:
  - binds a session to a single authenticated employee ID (no cross-user bleed)
  - tracks active incident/service strictly from verified MCP tool outcomes
  - tags cached incident/alert records with turn number and source tool
  - separates attempted, blocked, pending, granted, executed, and verified actions
  - ensures fresh backend state overrides stale memory (never treats model summaries
    as authoritative state)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class SessionIdentityError(ValueError):
    """Raised when a session ID is reused under a different authenticated user."""


@dataclass
class ProvenancedRecord:
    """A cached backend record tagged with turn number and MCP tool source."""

    data: dict[str, Any]
    source_tool: str
    turn_index: int
    is_fresh_for_turn: int = 0


@dataclass
class ActionRecord:
    """Structured lifecycle state for one attempted or completed operational action."""

    tool: str
    status: str  # rejected_by_agent_gate | rejected_by_server_policy | approval_pending |
                 # approval_granted | execution_failed | execution_completed |
                 # verified_succeeded | verification_failed | verification_unavailable
    turn_index: int
    incident_id: str | None = None
    service: str | None = None
    environment: str | None = None
    approval_id: str | None = None
    detail: str | None = None


@dataclass
class SessionMemory:
    """Isolated structured memory for one conversation session."""

    history: list[Any] = field(default_factory=list)
    turn_count: int = 0
    bound_user_id: str | None = None

    # Focused operational context (set strictly from verified MCP outcomes).
    active_incident_id: str | None = None
    active_service: str | None = None

    # Mandatory obligation tracking.
    opened_alert_ids: set[str] = field(default_factory=set)
    paged_incident_leads: set[tuple[str, str]] = field(default_factory=set)
    outstanding_obligations: list[str] = field(default_factory=list)

    # Action / approval tracking across turns.
    succeeded_mutating_tools: set[str] = field(default_factory=set)
    succeeded_mitigated: bool = False
    succeeded_note: bool = False
    granted_approval_ids: set[str] = field(default_factory=set)
    action_records: list[ActionRecord] = field(default_factory=list)
    approval_scopes: dict[str, dict[str, Any]] = field(default_factory=dict)

    # Known operational records (raw dicts for backward compatibility with evidence.py).
    known_incidents: dict[str, dict[str, Any]] = field(default_factory=dict)
    known_alerts: dict[str, dict[str, Any]] = field(default_factory=dict)
    incident_provenance: dict[str, ProvenancedRecord] = field(default_factory=dict)
    alert_provenance: dict[str, ProvenancedRecord] = field(default_factory=dict)

    def bind_user(self, user_id: str) -> None:
        """Bind this session to one employee ID and reject silent cross-user reuse."""
        norm = str(user_id or "").strip().upper()
        if not norm:
            return
        if self.bound_user_id is None:
            self.bound_user_id = norm
        elif self.bound_user_id != norm:
            raise SessionIdentityError(
                f"Session is bound to user {self.bound_user_id}; refusing request from {norm}. "
                "Start a new session_id for a different user."
            )

    def update_incidents(
        self,
        incidents: dict[str, dict[str, Any]],
        *,
        turn_index: int,
        source_tool: str = "mcp",
    ) -> None:
        for iid, rec in incidents.items():
            key = str(iid).upper()
            self.known_incidents[key] = dict(rec)
            self.incident_provenance[key] = ProvenancedRecord(
                data=dict(rec),
                source_tool=source_tool,
                turn_index=turn_index,
                is_fresh_for_turn=turn_index,
            )
            if self.active_incident_id is None:
                self.active_incident_id = key
            if rec.get("service") and self.active_service is None:
                self.active_service = str(rec["service"]).lower()

    def update_alerts(
        self,
        alerts: dict[str, dict[str, Any]],
        *,
        turn_index: int,
        source_tool: str = "mcp",
    ) -> None:
        for aid, rec in alerts.items():
            key = str(aid).upper()
            self.known_alerts[key] = dict(rec)
            self.alert_provenance[key] = ProvenancedRecord(
                data=dict(rec),
                source_tool=source_tool,
                turn_index=turn_index,
                is_fresh_for_turn=turn_index,
            )

    def record_action(
        self,
        *,
        tool: str,
        status: str,
        turn_index: int,
        incident_id: str | None = None,
        service: str | None = None,
        environment: str | None = None,
        approval_id: str | None = None,
        detail: str | None = None,
    ) -> None:
        self.action_records.append(
            ActionRecord(
                tool=tool,
                status=status,
                turn_index=turn_index,
                incident_id=str(incident_id).upper() if incident_id else None,
                service=str(service).lower() if service else None,
                environment=str(environment).lower() if environment else None,
                approval_id=str(approval_id).upper() if approval_id else None,
                detail=detail,
            )
        )

    def record_approval_scope(self, approval: dict[str, Any]) -> None:
        aid = str(approval.get("approval_id") or "").strip().upper()
        if not aid:
            return
        self.approval_scopes[aid] = {
            "approval_id": aid,
            "action": approval.get("action"),
            "service": approval.get("service"),
            "environment": approval.get("environment"),
            "incident_id": str(approval["incident_id"]).upper() if approval.get("incident_id") else None,
            "status": approval.get("status"),
        }

    def snapshot(self) -> dict[str, Any]:
        """Return a safe, structured summary for tracing and observability."""
        return {
            "bound_user_id": self.bound_user_id,
            "turn_count": self.turn_count,
            "active_incident_id": self.active_incident_id,
            "active_service": self.active_service,
            "known_incident_count": len(self.known_incidents),
            "known_alert_count": len(self.known_alerts),
            "action_count": len(self.action_records),
            "last_action_status": self.action_records[-1].status if self.action_records else None,
            "outstanding_obligations": list(self.outstanding_obligations),
        }
