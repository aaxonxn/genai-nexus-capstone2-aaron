"""Consistent Rich colour theme, severity badges, approval states, and glyph fallbacks."""
from __future__ import annotations

from dataclasses import dataclass

from rich import box
from rich.theme import Theme

VELDRA_THEME = Theme(
    {
        "brand": "bold bright_cyan",
        "heading": "bold white",
        "user": "bold bright_blue",
        "user.border": "bright_blue",
        "agent": "bold bright_cyan",
        "agent.border": "cyan",
        "ok": "bold green",
        "warn": "bold yellow",
        "err": "bold red",
        "muted": "dim white",
        "sev.critical": "bold bright_red",
        "sev.high": "bold dark_orange",
        "sev.medium": "bold yellow",
        "sev.low": "bold green",
        "sev.unknown": "dim white",
        "approval.pending": "bold yellow",
        "approval.approved": "bold green",
        "approval.rejected": "bold red",
        "approval.expired": "bold dark_orange",
        "approval.executed": "bold bright_green",
        "approval.failed": "bold bright_red",
        "inc.open": "bold yellow",
        "inc.investigating": "bold cyan",
        "inc.mitigated": "bold dark_orange",
        "inc.resolved": "bold green",
        "ev.verified": "bold green",
        "ev.partial": "bold yellow",
        "ev.unverified": "dim yellow",
        "ev.contradicted": "bold red",
        "hyp.confirmed": "bold green",
        "hyp.plausible": "bold cyan",
        "hyp.unverified": "bold yellow",
        "hyp.contradicted": "bold red",
    }
)


@dataclass(frozen=True)
class Glyphs:
    ok: str
    err: str
    warn: str
    info: str
    bullet: str
    prompt: str
    timeout: str
    box_style: box.Box


UNICODE_GLYPHS = Glyphs(
    ok="✓",
    err="✗",
    warn="!",
    info="•",
    bullet="•",
    prompt="›",
    timeout="⏱",
    box_style=box.ROUNDED,
)

ASCII_GLYPHS = Glyphs(
    ok="[OK]",
    err="[X]",
    warn="[!]",
    info="*",
    bullet="-",
    prompt=">",
    timeout="[T]",
    box_style=box.ASCII,
)


def get_glyphs(*, unicode_supported: bool = True) -> Glyphs:
    return UNICODE_GLYPHS if unicode_supported else ASCII_GLYPHS


def severity_badge(severity: object) -> tuple[str, str]:
    """Map numeric or string severity to ``(label, rich_style)``."""
    raw = str(severity or "").strip().lower()
    if raw in {"1", "sev 1", "sev1", "p1", "critical"}:
        return "SEV 1 · CRITICAL", "sev.critical"
    if raw in {"2", "sev 2", "sev2", "p2", "high"}:
        return "SEV 2 · HIGH", "sev.high"
    if raw in {"3", "sev 3", "sev3", "p3", "medium", "low"}:
        return "SEV 3 · LOW", "sev.low"
    if raw in {"warn", "warning"}:
        return "WARNING", "sev.medium"
    return (raw.upper() if raw else "UNKNOWN"), "sev.unknown"


def approval_badge(status: object) -> tuple[str, str]:
    """Map approval or remediation status to ``(label, rich_style)``."""
    raw = str(status or "").strip().lower()
    if raw in {"pending", "pending_approval", "pending approval"}:
        return "PENDING APPROVAL", "approval.pending"
    if raw in {"granted", "approved"}:
        return "APPROVED", "approval.approved"
    if raw in {"rejected", "denied"}:
        return "REJECTED", "approval.rejected"
    if raw == "expired":
        return "EXPIRED", "approval.expired"
    if raw in {"executed", "completed", "succeeded"}:
        return "EXECUTED", "approval.executed"
    if raw in {"failed", "error", "blocked"}:
        return "FAILED", "approval.failed"
    return (raw.upper() if raw else "UNKNOWN"), "muted"


def incident_status_badge(status: object, *, resolved_at: object = None) -> tuple[str, str]:
    """Map incident lifecycle state to ``(label, rich_style)`` without conflating mitigated/resolved."""
    raw = str(status or "").strip().lower()
    if raw == "open":
        return "OPEN", "inc.open"
    if raw == "investigating":
        return "INVESTIGATING", "inc.investigating"
    if raw == "mitigated":
        label = "MITIGATED (UNRESOLVED)" if not resolved_at else "MITIGATED"
        return label, "inc.mitigated"
    if raw == "resolved":
        return ("RESOLVED" if (resolved_at is not None and str(resolved_at).strip()) else "RESOLVED (MISSING TS)"), "inc.resolved"
    return (raw.upper() if raw else "UNKNOWN"), "muted"


def evidence_badge(status: object) -> tuple[str, str]:
    raw = str(status or "").strip().upper()
    if raw == "VERIFIED":
        return "VERIFIED", "ev.verified"
    if raw == "PARTIALLY VERIFIED":
        return "PARTIALLY VERIFIED", "ev.partial"
    if raw == "CONTRADICTED":
        return "CONTRADICTED", "ev.contradicted"
    return "UNVERIFIED", "ev.unverified"


def hypothesis_badge(status: object) -> tuple[str, str]:
    raw = str(status or "").strip().upper()
    if raw == "CONFIRMED":
        return "CONFIRMED", "hyp.confirmed"
    if raw == "PLAUSIBLE":
        return "PLAUSIBLE", "hyp.plausible"
    if raw == "CONTRADICTED":
        return "CONTRADICTED", "hyp.contradicted"
    return "UNVERIFIED", "hyp.unverified"
