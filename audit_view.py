#!/usr/bin/env python3
"""Read-only, human-readable audit log formatter for VELDRA.

Does NOT modify `data/backend.py`, the JSONL audit schema, or any audit file.
Supports:
  - `python audit_view.py` / `python audit_view.py --pretty`
  - `python audit_view.py --pretty --last 10 --changes-only`
  - `python audit_view.py --pretty --file path/to/audit.jsonl`
  - `python audit_view.py --pretty --trace traces/chat-xxxx.jsonl`
  - `python data/backend.py audit | python audit_view.py`

Standard library only (Python 3.10+).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import textwrap
from pathlib import Path
from typing import Any, Iterable, TextIO

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_AUDIT_PATH = REPO_ROOT / "data" / "work" / "audit.jsonl"

_ANSI_RESET = "\033[0m"
_ANSI_GREEN = "\033[32m"
_ANSI_RED = "\033[31m"
_ANSI_YELLOW = "\033[33m"
_ANSI_CYAN = "\033[36m"
_ANSI_DIM = "\033[2m"
_ANSI_BOLD = "\033[1m"

_FREEZE_ID_RE = re.compile(r"\b(FRZ-\d+)\b", re.IGNORECASE)
_POLICY_BLOCK_KEYWORDS = (
    "policy",
    "freeze",
    "not authorized",
    "unauthorized",
    "forbidden",
    "blocked",
    "approval required",
    "pending decision",
    "was rejected",
    "rejected by",
    "cannot set ",
    "cannot mark ",
    "already paged",
    "already has an active incident",
    "severity mismatch",
    "staging problems never get",
    "replicas must",
    "scaling a production service to 0",
    "no matching remediation",
    "do not execute",
    "not the incident lead",
)
_RULE = "=" * 60
_SUBRULE = "-" * 60


def _colorize(text: str, code: str, *, use_color: bool) -> str:
    if not use_color or not code:
        return text
    return f"{code}{text}{_ANSI_RESET}"


def _classify_outcome(ok: bool, error: str | None) -> str:
    """Classify an event as ``SUCCESS``, ``BLOCKED``, or ``FAILED``."""
    if ok:
        return "SUCCESS"
    low = str(error or "").lower()
    if any(tok in low for tok in _POLICY_BLOCK_KEYWORDS):
        return "BLOCKED"
    return "FAILED"


def _extract_policy_id(text: str | None) -> str | None:
    if not text:
        return None
    m = _FREEZE_ID_RE.search(str(text))
    return m.group(1).upper() if m else None


def _wrap_field(label: str, value: str, *, width: int = 78) -> list[str]:
    prefix = f"{label:<12}: "
    cont = " " * len(prefix)
    cleaned = " ".join(str(value).split())
    if not cleaned:
        return [f"{prefix}(none)"]
    wrapped = textwrap.wrap(
        cleaned,
        width=max(24, width - len(prefix)),
        break_long_words=True,
        break_on_hyphens=False,
    )
    if not wrapped:
        return [f"{prefix}{cleaned}"]
    lines = [f"{prefix}{wrapped[0]}"]
    lines.extend(f"{cont}{line}" for line in wrapped[1:])
    return lines


def _summarize_success_result(action: str, args: dict[str, Any], res: Any) -> str:
    if isinstance(res, dict):
        if action == "get_alert" and res.get("alert_id"):
            st = res.get("status")
            return f"Alert {res['alert_id']} retrieved" + (f" (status: {st})." if st else ".")
        if action == "get_incident" and res.get("incident_id"):
            st = res.get("status")
            return f"Incident {res['incident_id']} retrieved" + (f" (status: {st})." if st else ".")
        if action == "open_incident" and res.get("incident_id"):
            return f"Incident {res['incident_id']} opened ({res.get('severity') or 'severity recorded'})."
        if action == "update_incident" and res.get("incident_id"):
            st = res.get("status")
            return f"Incident {res['incident_id']} updated" + (f" (status: {st})." if st else ".")
        if action == "add_incident_note" and res.get("incident_id"):
            return f"Note added to incident {res['incident_id']}."
        if action == "rollback_deployment":
            new_dep = res.get("new_deploy_id")
            ver = res.get("version_now")
            orig = res.get("deploy_id") or args.get("deploy_id")
            parts = []
            if orig:
                parts.append(f"rolled back {orig}")
            if new_dep:
                parts.append(f"new deploy {new_dep}")
            if ver:
                parts.append(f"version {ver}")
            return "Rollback succeeded" + (f" ({', '.join(parts)})." if parts else ".")
        if action == "restart_service":
            svc = res.get("service") or args.get("service")
            env = res.get("environment") or args.get("environment")
            return f"Service {svc} ({env}) restarted." if svc else "Service restarted."
        if action == "scale_service":
            svc = res.get("service") or args.get("service")
            reps = res.get("replicas") if res.get("replicas") is not None else args.get("replicas")
            return f"Service {svc} scaled to {reps} replicas." if svc else "Service scaled."
        if action == "request_approval" and res.get("approval_id"):
            return f"Approval {res['approval_id']} recorded (status: {res.get('status') or 'unknown'})."
        if action == "page" and res.get("page_id"):
            to = (res.get("to") or {}).get("employee_id") if isinstance(res.get("to"), dict) else None
            return f"Page {res['page_id']} delivered" + (f" to {to}." if to else ".")
        if "items" in res and isinstance(res["items"], int):
            return f"Returned {res['items']} item(s)."
        if action == "decision_by_hand" and res.get("approval_id"):
            return f"Manual approval decision on {res['approval_id']} ({res.get('status')})."
    return f"{action} completed successfully."


def _normalize_audit_record(row: dict[str, Any], idx: int) -> dict[str, Any]:
    args = row.get("args") if isinstance(row.get("args"), dict) else {}
    res = row.get("result") if isinstance(row.get("result"), dict) else {}
    action = str(row.get("function") or "unknown")
    kind = str(row.get("kind") or "unknown").upper()
    ok = bool(row.get("ok"))
    err = row.get("error")
    err_str = str(err) if err is not None else None
    outcome = _classify_outcome(ok, err_str)

    # Extract identifiers strictly from fields present in the record.
    incident_id = res.get("incident_id") or args.get("incident_id")
    alert_id = res.get("alert_id") or args.get("alert_id")
    deploy_id = res.get("deploy_id") or args.get("deploy_id")
    new_deploy_id = res.get("new_deploy_id")
    approval_id = res.get("approval_id") or args.get("approval_id")
    service = res.get("service") or args.get("service")
    environment = res.get("environment") or args.get("environment")
    requested_by = args.get("requested_by") or res.get("requested_by")
    status = res.get("status")
    policy_id = _extract_policy_id(err_str) if not ok else None

    message = (
        _summarize_success_result(action, args, res)
        if ok
        else (err_str or f"{action} failed without error details.")
    )

    return {
        "index": idx,
        "seq": row.get("seq"),
        "now": row.get("now"),
        "wall_time": row.get("wall_time"),
        "action": action,
        "category": kind,
        "outcome": outcome,
        "incident_id": str(incident_id).upper() if incident_id else None,
        "alert_id": str(alert_id).upper() if alert_id else None,
        "deploy_id": str(deploy_id) if deploy_id else None,
        "new_deploy_id": str(new_deploy_id) if new_deploy_id else None,
        "approval_id": str(approval_id).upper() if approval_id else None,
        "service": str(service) if service else None,
        "environment": str(environment).upper() if environment else None,
        "requested_by": str(requested_by).upper() if requested_by else None,
        "status": str(status).upper() if status else None,
        "policy_id": policy_id,
        "message": message,
        "source": "audit",
    }


def _normalize_trace_tool_call(
    tc: dict[str, Any],
    turn: dict[str, Any],
    idx: int,
) -> dict[str, Any]:
    args = tc.get("arguments") if isinstance(tc.get("arguments"), dict) else {}
    res = tc.get("result") if isinstance(tc.get("result"), dict) else {}
    rec = (
        res.get("record")
        if isinstance(res.get("record"), dict)
        else (res.get("incident") if isinstance(res.get("incident"), dict) else res)
    )
    action = str(tc.get("name") or "unknown")
    ok = bool(tc.get("ok"))
    err = tc.get("error")
    err_str = str(err) if err is not None else None
    outcome = _classify_outcome(ok, err_str)
    category = (
        "CHANGE"
        if action in {
            "open_incident",
            "update_incident",
            "add_incident_note",
            "page_employee",
            "request_approval",
            "rollback_deployment",
            "restart_service",
            "scale_service",
        }
        else "READ"
    )
    incident_id = rec.get("incident_id") or args.get("incident_id")
    alert_id = rec.get("alert_id") or args.get("alert_id")
    deploy_id = rec.get("deploy_id") or args.get("deploy_id")
    new_deploy_id = rec.get("new_deploy_id")
    approval_id = rec.get("approval_id") or args.get("approval_id")
    service = rec.get("service") or args.get("service")
    environment = rec.get("environment") or args.get("environment")
    requested_by = args.get("requested_by") or turn.get("employee_id")
    status = rec.get("status")
    policy_id = _extract_policy_id(err_str)
    message = (
        _summarize_success_result(action, args, rec)
        if ok
        else (err_str or f"{action} failed without error details.")
    )
    return {
        "index": idx,
        "seq": None,
        "now": None,
        "wall_time": turn.get("timestamp"),
        "action": action,
        "category": category,
        "outcome": outcome,
        "incident_id": str(incident_id).upper() if incident_id else None,
        "alert_id": str(alert_id).upper() if alert_id else None,
        "deploy_id": str(deploy_id) if deploy_id else None,
        "new_deploy_id": str(new_deploy_id) if new_deploy_id else None,
        "approval_id": str(approval_id).upper() if approval_id else None,
        "service": str(service) if service else None,
        "environment": str(environment).upper() if environment else None,
        "requested_by": str(requested_by).upper() if requested_by else None,
        "status": str(status).upper() if status else None,
        "policy_id": policy_id,
        "message": message,
        "source": "trace",
    }


def parse_jsonl_events(
    lines: Iterable[str],
    *,
    is_trace: bool = False,
) -> tuple[list[dict[str, Any]], list[tuple[int, str]]]:
    """Parse JSONL lines into normalized events and ``(line_no, reason)`` warnings."""
    events: list[dict[str, Any]] = []
    warnings: list[tuple[int, str]] = []
    for line_no, raw in enumerate(lines, start=1):
        text = raw.strip()
        if not text:
            continue
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as exc:
            warnings.append((line_no, f"Malformed JSONL record skipped ({exc.msg})."))
            continue
        if not isinstance(obj, dict):
            warnings.append((line_no, "Malformed JSONL record skipped (expected JSON object)."))
            continue
        if is_trace:
            calls = obj.get("tool_calls")
            if not isinstance(calls, list):
                warnings.append((line_no, "Trace line missing tool_calls list."))
                continue
            for tc in calls:
                if isinstance(tc, dict):
                    events.append(_normalize_trace_tool_call(tc, obj, len(events) + 1))
        else:
            events.append(_normalize_audit_record(obj, len(events) + 1))
    return events, warnings


def format_audit_report(
    events: list[dict[str, Any]],
    *,
    warnings: list[tuple[int, str]] | None = None,
    use_color: bool = False,
    last: int | None = None,
    changes_only: bool = False,
    title: str = "VELDRA - AUDIT REPORT",
    source_label: str | None = None,
) -> str:
    """Format normalized audit/trace events into a clean, readable report."""
    filtered = [e for e in events if not (changes_only and e.get("category") == "READ")]
    if last is not None and last >= 0:
        filtered = filtered[-last:] if last > 0 else []

    out: list[str] = []
    out.append(_colorize(_RULE, _ANSI_CYAN, use_color=use_color))
    out.append(_colorize(title.center(60), _ANSI_BOLD + _ANSI_CYAN, use_color=use_color))
    out.append(_colorize(_RULE, _ANSI_CYAN, use_color=use_color))

    if source_label:
        out.append(f"Source      : {source_label}")

    incidents = sorted({e["incident_id"] for e in filtered if e.get("incident_id")})
    alerts = sorted({e["alert_id"] for e in filtered if e.get("alert_id")})
    envs = sorted({e["environment"] for e in filtered if e.get("environment")})
    if incidents:
        out.append(f"Incident    : {', '.join(incidents)}")
    if alerts:
        out.append(f"Alert       : {', '.join(alerts)}")
    if envs:
        out.append(f"Environment : {', '.join(envs)}")
    if source_label or incidents or alerts or envs:
        out.append("")

    if not filtered and not warnings:
        out.append("(no audit events to display)")
        out.append("")

    success_count = 0
    blocked_count = 0
    failed_count = 0

    for display_idx, ev in enumerate(filtered, start=1):
        outcome = ev["outcome"]
        if outcome == "SUCCESS":
            success_count += 1
            badge_color = _ANSI_GREEN
        elif outcome == "BLOCKED":
            blocked_count += 1
            badge_color = _ANSI_RED
        else:
            failed_count += 1
            badge_color = _ANSI_YELLOW

        seq_tag = f" [seq {ev['seq']}]" if ev.get("seq") is not None else ""
        header = f"EVENT {display_idx:02d}{seq_tag} | {outcome}"
        out.append(_colorize(_SUBRULE, _ANSI_DIM, use_color=use_color))
        out.append(_colorize(header, _ANSI_BOLD + badge_color, use_color=use_color))
        out.append(_colorize(_SUBRULE, _ANSI_DIM, use_color=use_color))

        if ev.get("now"):
            out.append(f"Sim Time    : {ev['now']}")
        if ev.get("wall_time"):
            out.append(f"Wall Time   : {ev['wall_time']}")
        out.append(f"Action      : {ev['action']}")
        out.append(f"Category    : {ev['category']}")
        if ev.get("service"):
            svc_line = ev["service"]
            if ev.get("environment"):
                svc_line = f"{svc_line} ({ev['environment'].lower()})"
            out.append(f"Service     : {svc_line}")
        if ev.get("incident_id"):
            out.append(f"Incident    : {ev['incident_id']}")
        if ev.get("alert_id"):
            out.append(f"Alert ID    : {ev['alert_id']}")
        if ev.get("deploy_id"):
            dep_val = ev["deploy_id"]
            if ev.get("new_deploy_id"):
                dep_val = f"{dep_val} -> {ev['new_deploy_id']}"
            out.append(f"Deployment  : {dep_val}")
        if ev.get("approval_id"):
            out.append(f"Approval    : {ev['approval_id']}")
        if ev.get("requested_by"):
            out.append(f"Actor       : {ev['requested_by']}")
        if ev.get("policy_id"):
            out.append(f"Policy      : {ev['policy_id']}")
        if ev.get("status"):
            out.append(f"Status      : {ev['status']}")
        result_lines = _wrap_field("Result", ev["message"])
        if outcome == "BLOCKED":
            result_lines = [_colorize(ln, _ANSI_RED, use_color=use_color) for ln in result_lines]
        elif outcome == "FAILED":
            result_lines = [_colorize(ln, _ANSI_YELLOW, use_color=use_color) for ln in result_lines]
        out.extend(result_lines)
        out.append("")

    for line_no, msg in (warnings or []):
        out.append(_colorize(_SUBRULE, _ANSI_DIM, use_color=use_color))
        out.append(_colorize(f"WARNING | LINE {line_no}", _ANSI_BOLD + _ANSI_YELLOW, use_color=use_color))
        out.append(_colorize(_SUBRULE, _ANSI_DIM, use_color=use_color))
        out.extend(_colorize(ln, _ANSI_YELLOW, use_color=use_color) for ln in _wrap_field("Detail", msg))
        out.append("")

    out.append(_colorize(_RULE, _ANSI_CYAN, use_color=use_color))
    out.append(_colorize("AUDIT SUMMARY".center(60), _ANSI_BOLD + _ANSI_CYAN, use_color=use_color))
    out.append(_colorize(_RULE, _ANSI_CYAN, use_color=use_color))
    out.append(f"{'Total Events':<19}: {len(filtered)}")
    out.append(_colorize(f"{'Successful':<19}: {success_count}", _ANSI_GREEN, use_color=use_color))
    out.append(_colorize(f"{'Policy Blocked':<19}: {blocked_count}", _ANSI_RED, use_color=use_color))
    out.append(_colorize(f"{'Failed':<19}: {failed_count}", _ANSI_YELLOW, use_color=use_color))
    if warnings:
        out.append(_colorize(f"{'Malformed Lines':<19}: {len(warnings)}", _ANSI_YELLOW, use_color=use_color))
    out.append(_colorize(_RULE, _ANSI_CYAN, use_color=use_color))
    return "\n".join(out)


def _resolve_default_audit_path() -> Path:
    env_audit = os.environ.get("VELDRA_AUDIT_LOG")
    if env_audit:
        return Path(env_audit)
    env_db = os.environ.get("VELDRA_DB")
    if env_db:
        return Path(env_db).resolve().parent / "audit.jsonl"
    return DEFAULT_AUDIT_PATH


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read-only pretty formatter for VELDRA audit logs and session traces."
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Format audit output as a structured report (default when run directly).",
    )
    parser.add_argument(
        "--file",
        default=None,
        help="Path to a JSONL audit log file (defaults to VELDRA_AUDIT_LOG or data/work/audit.jsonl).",
    )
    parser.add_argument(
        "--trace",
        default=None,
        help="Path to a JSONL conversation trace file (shows MCP policy blocks alongside calls).",
    )
    parser.add_argument(
        "--last",
        type=int,
        default=None,
        help="Show only the last N events.",
    )
    parser.add_argument(
        "--changes-only",
        action="store_true",
        help="Hide READ events and display only CHANGE / mutating events.",
    )
    color_group = parser.add_mutually_exclusive_group()
    color_group.add_argument("--color", action="store_true", help="Force ANSI colors.")
    color_group.add_argument("--no-color", action="store_true", help="Disable ANSI colors.")
    return parser


def main(argv: list[str] | None = None, *, stream: TextIO | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_stream = sys.stdout if stream is None else stream

    use_color = (
        True
        if args.color
        else (
            False
            if (args.no_color or os.environ.get("NO_COLOR"))
            else bool(getattr(out_stream, "isatty", lambda: False)())
        )
    )

    is_trace = bool(args.trace)
    title = "VELDRA - TRACE AUDIT REPORT" if is_trace else "VELDRA - AUDIT REPORT"

    if args.trace:
        path = Path(args.trace)
        if not path.exists():
            out_stream.write(
                format_audit_report([], use_color=use_color, title=title, source_label=f"{path} (not found)") + "\n"
            )
            return 0
        raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        source_label = str(path)
    elif args.file:
        path = Path(args.file)
        if not path.exists():
            out_stream.write(
                format_audit_report([], use_color=use_color, title=title, source_label=f"{path} (not found)") + "\n"
            )
            return 0
        raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        source_label = str(path)
    elif not sys.stdin.isatty():
        raw_lines = sys.stdin.read().splitlines()
        source_label = "stdin"
    else:
        path = _resolve_default_audit_path()
        if not path.exists():
            out_stream.write(
                format_audit_report([], use_color=use_color, title=title, source_label=f"{path} (not found)") + "\n"
            )
            return 0
        raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        source_label = str(path)

    events, warnings = parse_jsonl_events(raw_lines, is_trace=is_trace)
    report = format_audit_report(
        events,
        warnings=warnings,
        use_color=use_color,
        last=args.last,
        changes_only=bool(args.changes_only),
        title=title,
        source_label=source_label,
    )
    out_stream.write(report + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
