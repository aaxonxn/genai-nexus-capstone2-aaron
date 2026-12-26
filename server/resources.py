"""Read-only MCP resources exposing Veldra's official policy and runbook documents.

Uses an explicit URI-to-file allowlist so no dynamic path joining occurs.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

_DOCS_DIR = Path(__file__).resolve().parents[1] / "data" / "docs"


@dataclass(frozen=True)
class ResourceSpec:
    """Metadata for a single static Markdown resource."""

    uri: str
    name: str
    title: str
    description: str
    filename: str
    mime_type: str = "text/markdown"


RESOURCE_SPECS: tuple[ResourceSpec, ...] = (
    ResourceSpec(
        uri="policy://incident-severity-and-response",
        name="incident_severity_and_response_policy",
        title="Incident Severity and Response Policy",
        description=(
            "Veldra severity criteria (Sev 1-3), SLO table, incident lifecycle, "
            "deduplication, paging rules, staging policy, and untrusted-data rules (v3.2)."
        ),
        filename="incident_severity_and_response_policy.md",
    ),
    ResourceSpec(
        uri="policy://production-change",
        name="production_change_policy",
        title="Production Change Policy",
        description=(
            "Authorized production change requesters, approval workflow, change freeze "
            "calendar, fix selection, staging exemptions, and post-change duties (v4.0)."
        ),
        filename="production_change_policy.md",
    ),
    ResourceSpec(
        uri="runbook://checkout",
        name="runbook_checkout",
        title="Runbook: Checkout",
        description=(
            "Checkout dependency graph, latency/error troubleshooting, stale TLS session "
            "restart procedure, and normal issuer-decline noise."
        ),
        filename="runbook_checkout.md",
    ),
    ResourceSpec(
        uri="runbook://payments",
        name="runbook_payments",
        title="Runbook: Payments",
        description=(
            "Payments release regression checks, worker pool deadlock restart procedure, "
            "card provider outage escalation, and TLS certificate rotation notes."
        ),
        filename="runbook_payments.md",
    ),
)

_URI_MAP: dict[str, ResourceSpec] = {spec.uri: spec for spec in RESOURCE_SPECS}


def read_resource(uri: str) -> str:
    """Read an allowlisted policy or runbook document as UTF-8 text."""
    spec = _URI_MAP.get(uri)
    if spec is None:
        raise ValueError(
            f"Unknown resource URI {uri!r}. Available: {', '.join(_URI_MAP)}."
        )
    path = _DOCS_DIR / spec.filename
    if not path.is_file():
        raise FileNotFoundError(
            f"Official document missing at {path}. Ensure the Veldra ops pack is placed in data/."
        )
    return path.read_text(encoding="utf-8")


def register_resources(mcp: FastMCP) -> None:
    """Register all four official policy and runbook documents on the MCP server."""
    for spec in RESOURCE_SPECS:

        def _make_reader(target_uri: str):
            def _reader() -> str:
                return read_resource(target_uri)

            return _reader

        mcp.resource(
            uri=spec.uri,
            name=spec.name,
            title=spec.title,
            description=spec.description,
            mime_type=spec.mime_type,
        )(_make_reader(spec.uri))
