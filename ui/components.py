"""Pure Rich renderable components for the Veldra terminal chat interface.

All builders accept real structured data from `agent.core.respond_async_with_metadata()`
and never invent operational metrics, incident IDs, timestamps, or connection states.
"""
from __future__ import annotations

from typing import Any

from rich.console import Group, RenderableType
from rich.markdown import Markdown
from rich.padding import Padding
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from ui.formatter import (
    classify_error,
    format_model_name,
    format_tool_args,
    redact_display_text,
)
from ui.theme import (
    approval_badge,
    evidence_badge,
    get_glyphs,
    hypothesis_badge,
    incident_status_badge,
    severity_badge,
)


_SUGGESTED_PROMPTS: tuple[str, ...] = (
    "List active alerts and open production incidents.",
    "Check payments service health and recent deployments.",
    "Investigate the latest critical alert (read-only).",
    "Summarize the checkout service status and error rate.",
)


def _format_freeze_badge(active_freeze: dict[str, Any] | None, g: Any) -> Text | None:
    if not isinstance(active_freeze, dict):
        return None
    if active_freeze.get("active"):
        freeze = active_freeze.get("freeze") if isinstance(active_freeze.get("freeze"), dict) else {}
        fid = freeze.get("freeze_id") or "ACTIVE"
        name = freeze.get("name") or "Production change freeze"
        ends = freeze.get("ends_at") or "unknown"
        return Text(f"{g.warn} {fid} · {name} (ends {ends})", style="warn")
    if "active" in active_freeze:
        return Text(f"{g.ok} No active production freeze", style="ok")
    return None


def render_welcome_screen(
    *,
    engineer_id: str,
    engineer_name: str | None = None,
    model_name: str | None = None,
    mcp_verified: bool = False,
    mcp_tool_count: int | None = None,
    mcp_error: str | None = None,
    quota_available: int | None = None,
    quota_total: int | None = None,
    quota_active_slot: str | None = None,
    credentials_configured: bool = True,
    credentials_status: str | None = None,
    credentials_error: str | None = None,
    simulated_now_utc: str | None = None,
    active_freeze: dict[str, Any] | None = None,
    session_id: str = "",
    trace_path: str = "",
    unicode_supported: bool = True,
) -> Group:
    """Render a compact, uncluttered startup banner strictly from verified state."""
    del quota_active_slot, credentials_error, simulated_now_utc
    g = get_glyphs(unicode_supported=unicode_supported)

    title = Text()
    title.append("V E L D R A\n", style="brand")
    title.append("AI INCIDENT RESPONSE AGENT", style="heading")

    meta = Table.grid(padding=(0, 2))
    meta.add_column(style="muted", no_wrap=True)
    meta.add_column(style="white")

    meta.add_row("MODEL", format_model_name(model_name))

    if mcp_verified:
        suffix = f" ({mcp_tool_count} tools)" if mcp_tool_count is not None else ""
        meta.add_row("MCP", Text(f"{g.ok} Verified{suffix}", style="ok"))
    else:
        detail = f" ({redact_display_text(mcp_error)[:48]})" if mcp_error else ""
        meta.add_row("MCP", Text(f"{g.err} Unverified{detail}", style="warn"))

    eng_label = f"{engineer_name} ({engineer_id})" if engineer_name else engineer_id
    meta.add_row("ENGINEER", eng_label)

    if isinstance(active_freeze, dict) and active_freeze.get("active"):
        freeze_text = _format_freeze_badge(active_freeze, g)
        if freeze_text is not None:
            meta.add_row("FREEZE", freeze_text)

    if credentials_status == "error":
        overall = Text(f"{g.warn} Degraded", style="warn")
    elif credentials_status == "missing" or (credentials_status is None and not credentials_configured):
        overall = Text(f"{g.warn} Setup required", style="warn")
    elif quota_total is not None and quota_available is not None and quota_available <= 0:
        overall = Text(f"{g.warn} Degraded (unavailable)", style="warn")
    elif mcp_verified:
        overall = Text(f"{g.ok} Operational", style="ok")
    else:
        overall = Text(f"{g.warn} Degraded", style="warn")

    meta.add_row("STATUS", overall)
    if session_id:
        meta.add_row("SESSION", Text(session_id, style="muted"))
    if trace_path:
        meta.add_row("TRACE", Text(trace_path, style="muted"))

    inner = Group(
        Padding(title, (0, 0, 1, 0)),
        meta,
    )
    banner = Panel(
        Padding(inner, (0, 2)),
        box=g.box_style,
        border_style="cyan",
        padding=(0, 1),
    )

    greeting = Text()
    who = engineer_name.split()[0] if engineer_name else engineer_id
    greeting.append(f"Welcome back, {who}. ", style="heading")
    greeting.append("Ready to investigate incidents.", style="muted")

    return Group(banner, greeting, Text(""))


def render_user_panel(user_id: str, message: str, *, unicode_supported: bool = True) -> Panel:
    g = get_glyphs(unicode_supported=unicode_supported)
    safe_msg = redact_display_text(message)
    title = Text()
    title.append(f"YOU {g.info} {user_id}", style="user")
    return Panel(
        Text(safe_msg, style="white"),
        title=title,
        title_align="left",
        border_style="user.border",
        box=g.box_style,
        padding=(0, 2),
    )


def render_agent_panel(
    reply: str,
    *,
    model: str | None = None,
    duration_ms: float | None = None,
    stop_reason: str | None = None,
    unicode_supported: bool = True,
) -> Panel:
    g = get_glyphs(unicode_supported=unicode_supported)
    safe_reply = redact_display_text(reply)
    title = Text("VELDRA", style="agent")
    sub_parts: list[str] = []
    if model:
        sub_parts.append(str(model))
    if duration_ms is not None:
        sub_parts.append(f"{duration_ms / 1000.0:.2f}s" if duration_ms >= 1000 else f"{duration_ms:.0f} ms")
    if stop_reason and stop_reason != "completed":
        sub_parts.append(str(stop_reason))
    subtitle = Text(" · ".join(sub_parts), style="muted") if sub_parts else None
    border = "warn" if stop_reason in {"incomplete_policy_obligations", "unverified_action_claim", "max_tool_steps"} else (
        "err" if stop_reason == "llm_error" else "agent.border"
    )
    return Panel(
        Markdown(safe_reply),
        title=title,
        title_align="left",
        subtitle=subtitle,
        subtitle_align="right",
        border_style=border,
        box=g.box_style,
        padding=(1, 2),
    )


def render_incident_panel(incident: dict[str, Any], *, unicode_supported: bool = True) -> Panel:
    """Render a single incident card using only real returned fields."""
    g = get_glyphs(unicode_supported=unicode_supported)
    sev_label, sev_style = severity_badge(incident.get("severity"))
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="muted", no_wrap=True)
    grid.add_column(style="white")

    grid.add_row("Incident ID", Text(str(incident.get("incident_id") or "—"), style="heading"))
    if incident.get("title"):
        grid.add_row("Title", redact_display_text(incident["title"]))
    if incident.get("service"):
        grid.add_row("Service", str(incident["service"]))
    if incident.get("environment"):
        grid.add_row("Environment", str(incident["environment"]))
    grid.add_row("Severity", Text(sev_label, style=sev_style))
    if incident.get("status"):
        st_label, st_style = incident_status_badge(incident.get("status"), resolved_at=incident.get("resolved_at"))
        grid.add_row("Status", Text(st_label, style=st_style))
    if incident.get("alert_id"):
        grid.add_row("Alert ID", str(incident["alert_id"]))
    if incident.get("incident_lead"):
        lead = incident["incident_lead"]
        if isinstance(lead, dict):
            lead_txt = f"{lead.get('name', '')} ({lead.get('employee_id', '')})".strip()
        else:
            lead_txt = str(lead)
        grid.add_row("Lead", lead_txt)
    if incident.get("pages_count") is not None:
        grid.add_row("Pages Sent", str(incident["pages_count"]))
    if incident.get("error_rate_5m_pct") is not None:
        grid.add_row("Error Rate (5m)", f"{incident['error_rate_5m_pct']}%")
    if incident.get("latency_p95_5m_ms") is not None:
        grid.add_row("p95 Latency (5m)", f"{incident['latency_p95_5m_ms']} ms")

    border = "red" if sev_style == "sev.critical" else ("dark_orange" if sev_style == "sev.high" else "cyan")
    return Panel(
        grid,
        title=Text("INCIDENT DETAILS", style="heading"),
        title_align="left",
        border_style=border,
        box=g.box_style,
        padding=(0, 2),
    )


def render_incidents_table(incidents: list[dict[str, Any]], *, unicode_supported: bool = True) -> Table:
    """Render multiple incidents in a readable severity-coloured Rich table."""
    g = get_glyphs(unicode_supported=unicode_supported)
    table = Table(
        title="INCIDENTS",
        title_style="heading",
        box=g.box_style,
        border_style="cyan",
        header_style="bold white",
        expand=True,
    )
    table.add_column("ID", style="bold white", no_wrap=True)
    table.add_column("Service", no_wrap=True)
    table.add_column("Env", no_wrap=True)
    table.add_column("Severity", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    table.add_column("Title")

    for inc in incidents:
        sev_label, sev_style = severity_badge(inc.get("severity"))
        st_label, st_style = incident_status_badge(inc.get("status"), resolved_at=inc.get("resolved_at"))
        table.add_row(
            str(inc.get("incident_id") or "—"),
            str(inc.get("service") or "—"),
            str(inc.get("environment") or "—"),
            Text(sev_label, style=sev_style),
            Text(st_label, style=st_style),
            redact_display_text(inc.get("title") or "—"),
        )
    return table


def render_alerts_table(alerts: list[dict[str, Any]], *, unicode_supported: bool = True) -> Table:
    g = get_glyphs(unicode_supported=unicode_supported)
    table = Table(
        title="ALERTS",
        title_style="heading",
        box=g.box_style,
        border_style="yellow",
        header_style="bold white",
        expand=True,
    )
    table.add_column("Alert ID", style="bold white", no_wrap=True)
    table.add_column("Service", no_wrap=True)
    table.add_column("Env", no_wrap=True)
    table.add_column("Level", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    table.add_column("Title")

    for al in alerts:
        lvl = str(al.get("level") or "—").upper()
        lvl_style = "sev.critical" if lvl == "CRITICAL" else ("warn" if lvl == "WARN" else "white")
        table.add_row(
            str(al.get("alert_id") or "—"),
            str(al.get("service") or "—"),
            str(al.get("environment") or "—"),
            Text(lvl, style=lvl_style),
            str(al.get("status") or "—").upper(),
            redact_display_text(al.get("title") or "—"),
        )
    return table


def render_approval_panel(
    approval: dict[str, Any],
    *,
    executed: bool = False,
    failed: bool = False,
    unicode_supported: bool = True,
) -> Panel:
    """Render an approval card with distinct PENDING/APPROVED/REJECTED/EXPIRED/EXECUTED/FAILED states."""
    g = get_glyphs(unicode_supported=unicode_supported)
    raw_status = "failed" if failed else ("executed" if executed else approval.get("status"))
    label, style = approval_badge(raw_status)
    reused_note = " (reused)" if approval.get("reused") else ""

    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="muted", no_wrap=True)
    grid.add_column(style="white")

    if approval.get("approval_id"):
        grid.add_row("Approval ID", Text(f"{approval['approval_id']}{reused_note}", style="heading"))
    if approval.get("action"):
        grid.add_row("Action", str(approval["action"]))
    if approval.get("service"):
        grid.add_row("Service", str(approval["service"]))
    if approval.get("environment"):
        grid.add_row("Environment", str(approval["environment"]))
    if approval.get("deploy_id"):
        grid.add_row("Deploy ID", str(approval["deploy_id"]))
    if approval.get("replicas") is not None:
        grid.add_row("Replicas", str(approval["replicas"]))
    if approval.get("incident_id"):
        grid.add_row("Incident ID", str(approval["incident_id"]))
    if approval.get("approver"):
        appr = approval["approver"]
        if isinstance(appr, dict):
            appr_txt = f"{appr.get('name', '')} ({appr.get('employee_id', '')})".strip()
        else:
            appr_txt = str(appr)
        grid.add_row("Approver", appr_txt)
    if approval.get("reason"):
        grid.add_row("Reason", redact_display_text(approval["reason"]))
    grid.add_row("Status", Text(label, style=style))

    if label == "PENDING APPROVAL":
        note = "\nThis operation requires authorised approval before execution."
        title = "APPROVAL REQUIRED"
        border = "yellow"
    elif label == "APPROVED":
        note = "\nApproved — remediation has NOT yet been confirmed executed."
        title = "APPROVAL STATUS"
        border = "green"
    elif label == "EXECUTED":
        note = "\nRemediation execution confirmed by MCP tool response."
        title = "REMEDIATION EXECUTED"
        border = "bright_green"
    elif label == "REJECTED":
        note = "\nApproval was rejected — do not execute this change."
        title = "APPROVAL REJECTED"
        border = "red"
    elif label == "EXPIRED":
        note = "\nApproval expired — a fresh approval is required."
        title = "APPROVAL EXPIRED"
        border = "dark_orange"
    else:
        note = "\nOperation failed or was blocked by policy."
        title = "APPROVAL / EXECUTION FAILED"
        border = "red"

    return Panel(
        Group(grid, Text(note, style="muted")),
        title=Text(title, style=style),
        title_align="left",
        border_style=border,
        box=g.box_style,
        padding=(0, 2),
    )


def render_mcp_activity_panel(
    tool_calls: list[dict[str, Any]],
    *,
    policy_nudges: list[str] | None = None,
    unicode_supported: bool = True,
) -> Panel:
    """Render actual MCP tool executions (success, failed, timed out) cleanly."""
    g = get_glyphs(unicode_supported=unicode_supported)
    table = Table.grid(padding=(0, 1))
    table.add_column(no_wrap=True)
    table.add_column(style="white", no_wrap=True)
    table.add_column(style="muted")
    table.add_column(style="muted", justify="right", no_wrap=True)

    for tc in tool_calls:
        ok = bool(tc.get("ok"))
        err_txt = redact_display_text(tc.get("error") or "")
        is_timeout = (not ok) and ("timeout" in err_txt.lower() or "timed out" in err_txt.lower())
        if ok:
            glyph = Text(g.ok, style="ok")
            name_style = "white"
        elif is_timeout:
            glyph = Text(g.timeout, style="warn")
            name_style = "yellow"
        else:
            glyph = Text(g.err, style="err")
            name_style = "red"

        args_summary = format_tool_args(tc.get("arguments"))
        detail = args_summary
        if not ok and err_txt:
            short_err = err_txt if len(err_txt) <= 72 else err_txt[:69] + "..."
            detail = f"{args_summary}  -> {short_err}" if args_summary else short_err
        dur = tc.get("duration_ms")
        dur_txt = f"{dur:.0f} ms" if isinstance(dur, (int, float)) else ""
        table.add_row(glyph, Text(str(tc.get("name") or "unknown"), style=name_style), detail, dur_txt)

    parts: list[RenderableType] = [table]
    if policy_nudges:
        nudge_text = Text()
        nudge_text.append(f"\n{g.warn} Policy completeness check(s): ", style="warn")
        nudge_text.append(", ".join(redact_display_text(n) for n in policy_nudges), style="muted")
        parts.append(nudge_text)

    ok_count = sum(1 for tc in tool_calls if tc.get("ok"))
    fail_count = len(tool_calls) - ok_count
    footer = f"{ok_count} succeeded" + (f", {fail_count} blocked/failed" if fail_count else "")
    return Panel(
        Group(*parts),
        title=Text("MCP ACTIVITY", style="heading"),
        title_align="left",
        subtitle=Text(footer, style="muted"),
        subtitle_align="right",
        border_style="dim cyan" if fail_count == 0 else "yellow",
        box=g.box_style,
        padding=(0, 2),
    )


def render_action_verification_panel(
    action_summary: dict[str, Any] | None,
    unverified_action_claims: list[str] | None = None,
    unfulfilled_obligations: list[str] | None = None,
    *,
    verification_results: list[dict[str, Any]] | None = None,
    unicode_supported: bool = True,
) -> Panel | None:
    """Render grounded action-verification lines from `agent.core._summarize_turn_actions()`."""
    g = get_glyphs(unicode_supported=unicode_supported)
    lines: list[Text] = []
    summary = action_summary or {}

    for entry in summary.get("succeeded") or []:
        if isinstance(entry, str):
            lines.append(Text(f"{g.ok} Confirmed: {entry}", style="ok"))
            continue
        if not isinstance(entry, dict):
            continue
        tool = str(entry.get("tool") or "action")
        if tool == "open_incident":
            iid = entry.get("incident_id") or ""
            sev = entry.get("severity")
            sev_txt = f" (Sev {sev})" if sev is not None else ""
            lines.append(Text(f"{g.ok} Incident opened: {iid}{sev_txt}".strip(), style="ok"))
        elif tool == "update_incident":
            iid = entry.get("incident_id") or ""
            st = entry.get("status")
            note_txt = " + note added" if entry.get("note_added") else ""
            st_txt = f" -> {st}" if st else ""
            lines.append(Text(f"{g.ok} Incident updated: {iid}{st_txt}{note_txt}".strip(), style="ok"))
        elif tool == "add_incident_note":
            iid = entry.get("incident_id") or ""
            lines.append(Text(f"{g.ok} Incident note added: {iid}".strip(), style="ok"))
        elif tool == "page_employee":
            emp = entry.get("employee_id") or ""
            iid = entry.get("incident_id") or ""
            lines.append(Text(f"{g.ok} Paged {emp} for {iid}".strip(), style="ok"))
        elif tool == "request_approval":
            aid = entry.get("approval_id") or ""
            st = str(entry.get("status") or "recorded").upper()
            lines.append(Text(f"{g.ok} Approval {aid}: {st}".strip(), style="ok"))
        elif tool == "rollback_deployment":
            dep = entry.get("deploy_id") or ""
            lines.append(Text(f"{g.ok} Rollback executed: {dep}".strip(), style="ok"))
        elif tool == "restart_service":
            svc = entry.get("service") or ""
            env = entry.get("environment") or ""
            lines.append(Text(f"{g.ok} Service restarted: {svc} ({env})".strip(), style="ok"))
        elif tool == "scale_service":
            svc = entry.get("service") or ""
            rep = entry.get("replicas")
            lines.append(Text(f"{g.ok} Service scaled: {svc} -> {rep} replicas".strip(), style="ok"))
        else:
            lines.append(Text(f"{g.ok} Confirmed: {tool}", style="ok"))

    for entry in summary.get("pending_approvals") or []:
        if isinstance(entry, dict):
            aid = entry.get("approval_id") or ""
            act = entry.get("action") or ""
            svc = entry.get("service") or ""
            detail = " ".join(x for x in (aid, f"({act} {svc})".strip() if (act or svc) else "") if x)
            lines.append(Text(f"{g.warn} Approval pending: {detail}".strip(), style="warn"))
        else:
            lines.append(Text(f"{g.warn} Approval pending: {entry}", style="warn"))

    for entry in summary.get("failed_or_blocked") or []:
        if isinstance(entry, dict):
            tool = str(entry.get("tool") or "action")
            label = "Blocked by policy" if entry.get("blocked_by_policy") else "Failed"
            if entry.get("status") == "rejected" and entry.get("approval_id"):
                lines.append(
                    Text(f"{g.err} Approval rejected: {entry['approval_id']}", style="err")
                )
            else:
                err = redact_display_text(entry.get("error") or "")
                short = err if len(err) <= 68 else err[:65] + "..."
                lines.append(
                    Text(f"{g.err} {label}: {tool}" + (f" ({short})" if short else ""), style="err")
                )
        else:
            lines.append(Text(f"{g.err} Failed/blocked: {entry}", style="err"))

    for ver in (verification_results if verification_results is not None else (summary.get("verification_results") or [])):
        if not isinstance(ver, dict):
            continue
        if ver.get("recovery_status") == "recovery_not_confirmed":
            lines.append(
                Text(
                    f"{g.warn} Recovery NOT confirmed ({ver.get('tool') or 'change'}): "
                    f"{redact_display_text(ver.get('recovery_detail') or 'telemetry/alert unchanged')}",
                    style="warn",
                )
            )

    for claim in (unverified_action_claims or []):
        lines.append(Text(f"{g.warn} Unverified claim caught: {redact_display_text(claim)}", style="warn"))
    for ob in (unfulfilled_obligations or []):
        lines.append(Text(f"{g.warn} Unfulfilled obligation: {redact_display_text(ob)}", style="warn"))

    if not lines:
        return None

    has_issue = bool(
        unverified_action_claims
        or unfulfilled_obligations
        or (summary.get("failed_or_blocked") or [])
        or any(
            isinstance(v, dict) and v.get("recovery_status") == "recovery_not_confirmed"
            for v in (verification_results if verification_results is not None else (summary.get("verification_results") or []))
        )
    )
    return Panel(
        Group(*lines),
        title=Text("ACTION VERIFICATION", style="heading"),
        title_align="left",
        border_style="yellow" if has_issue else "green",
        box=g.box_style,
        padding=(0, 2),
    )


def render_error_panel(exc: Exception, *, unicode_supported: bool = True) -> Panel:
    g = get_glyphs(unicode_supported=unicode_supported)
    title, msg, hint = classify_error(exc)
    body = Text()
    body.append(f"{g.err} {msg}\n", style="err")
    body.append(f"\nNext step: {hint}", style="muted")
    return Panel(
        body,
        title=Text(title, style="err"),
        title_align="left",
        border_style="red",
        box=g.box_style,
        padding=(0, 2),
    )


def render_help_panel(*, unicode_supported: bool = True) -> Panel:
    g = get_glyphs(unicode_supported=unicode_supported)
    table = Table.grid(padding=(0, 3))
    table.add_column(style="bold cyan", no_wrap=True)
    table.add_column(style="white")
    table.add_row("help", "Show this command reference")
    table.add_row("status", "Show session, MCP verification, and cached Gemini quota (no API probe)")
    table.add_row("clear", "Clear the terminal screen (keeps conversation memory intact)")
    table.add_row("exit / quit", "Exit the interactive session cleanly (also Ctrl-D or Ctrl-C)")
    table.add_row('""" ... """', "Enter a multiline prompt spanning multiple lines")
    table.add_row("line \\", "Continue a prompt onto the next line with a trailing backslash")
    return Panel(
        table,
        title=Text("COMMANDS", style="heading"),
        title_align="left",
        border_style="cyan",
        box=g.box_style,
        padding=(0, 2),
    )


def render_status_panel(
    *,
    session_id: str,
    user_id: str,
    trace_path: str,
    model_name: str | None,
    mcp_verified: bool,
    mcp_tool_count: int | None,
    quota_snapshot: dict[str, Any] | None,
    simulated_now_utc: str | None = None,
    active_freeze: dict[str, Any] | None = None,
    unicode_supported: bool = True,
) -> Panel:
    g = get_glyphs(unicode_supported=unicode_supported)
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="muted", no_wrap=True)
    grid.add_column(style="white")

    grid.add_row("Session", session_id)
    grid.add_row("Engineer", user_id)
    grid.add_row("Trace", trace_path)
    grid.add_row("Model", format_model_name(model_name))
    grid.add_row(
        "MCP",
        Text(
            f"{g.ok} Verified ({mcp_tool_count} tools)" if mcp_verified else f"{g.err} Unverified",
            style="ok" if mcp_verified else "warn",
        ),
    )
    if quota_snapshot and quota_snapshot.get("configured"):
        avail = quota_snapshot.get("available_projects", 0)
        total = quota_snapshot.get("configured_projects", 0)
        grid.add_row(
            "Gemini Quota",
            Text(f"{avail}/{total} cached available (rotation: {'on' if quota_snapshot.get('rotation_enabled') else 'off'})", style="ok" if avail else "warn"),
        )
        for p in quota_snapshot.get("projects", []):
            slot = str(p.get("slot_id") or "")
            st = str(p.get("status") or "unknown")
            elig = bool(p.get("eligible"))
            ra = p.get("retry_after")
            src = p.get("retry_after_source")
            detail = f" (retry after {ra}, {src})" if ra else ""
            grid.add_row(
                f"  {slot}",
                Text(f"{g.ok if elig else g.warn} {st}{detail}", style="ok" if elig else "warn"),
            )
    elif quota_snapshot and quota_snapshot.get("credentials_status") == "error":
        err_kind = redact_display_text(quota_snapshot.get("error") or "unknown error")
        grid.add_row("Gemini Quota", Text(f"{g.err} State/init error ({err_kind})", style="err"))
    elif quota_snapshot:
        grid.add_row("Gemini Quota", Text(f"{g.err} Missing API credentials", style="err"))

    if simulated_now_utc:
        grid.add_row("Sim Clock", Text(f"{simulated_now_utc} (simulated snapshot, NOT wall-clock)", style="cyan"))
    freeze_text = _format_freeze_badge(active_freeze, g)
    if freeze_text is not None:
        grid.add_row("Freeze", freeze_text)

    return Panel(
        grid,
        title=Text("SYSTEM STATUS (CACHED — NO LIVE PROBE)", style="heading"),
        title_align="left",
        border_style="cyan",
        box=g.box_style,
        padding=(0, 2),
    )


def _action_execution_flags(tool_calls: list[dict[str, Any]], approval: dict[str, Any]) -> tuple[bool, bool]:
    """Determine if a matching remediation tool actually executed or failed in this turn."""
    action = str(approval.get("action") or "").lower()
    tool_map = {
        "rollback": "rollback_deployment",
        "restart": "restart_service",
        "scale": "scale_service",
    }
    target_tool = tool_map.get(action)
    if not target_tool:
        return False, False
    executed = False
    failed = False
    for tc in tool_calls:
        if tc.get("name") != target_tool:
            continue
        args = tc.get("arguments") or {}
        if approval.get("service") and str(args.get("service") or "").lower() != str(approval["service"]).lower():
            continue
        if approval.get("environment") and str(args.get("environment") or "").lower() != str(approval["environment"]).lower():
            continue
        if tc.get("ok"):
            executed = True
        else:
            failed = True
    return executed, failed


def render_evidence_panel(
    evidence_report: dict[str, Any] | None,
    *,
    unicode_supported: bool = True,
) -> Panel | None:
    """Render concise evidence-grounding, lifecycle-inconsistency, and hypothesis checks.

    Returns ``None`` on clean routine turns so normal replies remain uncluttered.
    """
    if not evidence_report:
        return None
    g = get_glyphs(unicode_supported=unicode_supported)
    inconsistencies = evidence_report.get("inconsistencies") or []
    findings = evidence_report.get("integrity_findings") or []
    dups = (evidence_report.get("duplicate_executions") or {}).get("repeated_executions") or []
    traffic = (evidence_report.get("traffic_hypothesis") or {}).get("by_service") or {}
    notable_traffic = {k: v for k, v in traffic.items() if v.get("status") in {"CONTRADICTED", "PLAUSIBLE"}}

    if not (inconsistencies or findings or dups or notable_traffic):
        return None

    lines: list[Text] = []
    sim_now = (evidence_report.get("clock") or {}).get("simulated_operational_time_utc")
    if sim_now:
        t = Text()
        t.append("Simulated operational time: ", style="muted")
        t.append(sim_now, style="white")
        lines.append(t)

    for f in findings:
        ev_label, ev_style = evidence_badge("CONTRADICTED")
        line = Text()
        line.append(f"{g.err} [{ev_label}] ", style=ev_style)
        line.append(redact_display_text(f.get("detail") or f.get("code") or ""), style="white")
        lines.append(line)

    for inc in inconsistencies:
        ev_label, ev_style = evidence_badge("PARTIALLY VERIFIED")
        line = Text()
        line.append(f"{g.warn} [{ev_label}] ", style=ev_style)
        line.append(redact_display_text(inc.get("detail") or ""), style="white")
        lines.append(line)

    for rep in dups:
        line = Text()
        line.append(f"{g.warn} [REPEATED] ", style="warn")
        line.append(
            f"{rep.get('action')} on {rep.get('service')} ({rep.get('environment')}) "
            f"executed {rep.get('execution_count')}x "
            f"(approval {rep.get('approval_id') or 'none'})",
            style="white",
        )
        lines.append(line)

    for svc, info in sorted(notable_traffic.items()):
        h_label, h_style = hypothesis_badge(info.get("status"))
        line = Text()
        line.append(f"{g.info} Traffic ({svc}) [{h_label}]: ", style=h_style)
        line.append(redact_display_text(info.get("reason") or ""), style="muted")
        lines.append(line)

    has_contradiction = bool(findings) or any(v.get("status") == "CONTRADICTED" for v in notable_traffic.values())
    return Panel(
        Group(*lines),
        title=Text("EVIDENCE & LIFECYCLE CHECK", style="heading"),
        title_align="left",
        border_style="red" if has_contradiction else "yellow",
        box=g.box_style,
        padding=(0, 2),
    )


def render_turn_result(
    turn: dict[str, Any],
    *,
    show_tools: bool = True,
    unicode_supported: bool = True,
) -> list[RenderableType]:
    """Build all Rich renderables for one completed agent turn in logical order."""
    items: list[RenderableType] = []
    tool_calls = list(turn.get("tool_calls") or [])

    if show_tools and tool_calls:
        items.append(
            render_mcp_activity_panel(
                tool_calls,
                policy_nudges=turn.get("policy_nudges"),
                unicode_supported=unicode_supported,
            )
        )

    cards = turn.get("structured_cards") or {}
    alerts = list(cards.get("alerts") or [])
    if alerts:
        items.append(render_alerts_table(alerts, unicode_supported=unicode_supported))

    incidents = list(cards.get("incidents") or [])
    if len(incidents) == 1:
        items.append(render_incident_panel(incidents[0], unicode_supported=unicode_supported))
    elif len(incidents) > 1:
        items.append(render_incidents_table(incidents, unicode_supported=unicode_supported))

    for appr in cards.get("approvals") or []:
        executed, failed = _action_execution_flags(tool_calls, appr)
        items.append(
            render_approval_panel(
                appr,
                executed=executed,
                failed=failed,
                unicode_supported=unicode_supported,
            )
        )

    items.append(
        render_agent_panel(
            str(turn.get("reply") or ""),
            model=turn.get("model"),
            duration_ms=turn.get("duration_ms"),
            stop_reason=turn.get("stop_reason"),
            unicode_supported=unicode_supported,
        )
    )

    verif = render_action_verification_panel(
        turn.get("action_summary"),
        turn.get("unverified_action_claims"),
        turn.get("unfulfilled_obligations"),
        verification_results=turn.get("verification_results"),
        unicode_supported=unicode_supported,
    )
    if verif is not None:
        items.append(verif)

    ev_panel = render_evidence_panel(
        turn.get("evidence_report"),
        unicode_supported=unicode_supported,
    )
    if ev_panel is not None:
        items.append(ev_panel)

    return items
