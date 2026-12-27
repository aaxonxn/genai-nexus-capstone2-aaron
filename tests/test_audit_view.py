"""Unit tests for the read-only audit_view.py formatter."""
from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import audit_view  # noqa: E402


def test_original_backend_audit_command_still_works(tmp_path: Path):
    audit_file = tmp_path / "audit.jsonl"
    row = {
        "seq": 1,
        "now": "2026-12-19T10:37:00Z",
        "wall_time": "2026-12-27T12:00:00Z",
        "function": "get_alert",
        "kind": "read",
        "args": {"alert_id": "ALT-7840"},
        "ok": True,
        "result": {"alert_id": "ALT-7840", "status": "firing"},
    }
    audit_file.write_text(json.dumps(row) + "\n", encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "data" / "backend.py"), "audit"],
        capture_output=True,
        text=True,
        check=True,
        env={"VELDRA_AUDIT_LOG": str(audit_file)},
    )
    parsed = json.loads(proc.stdout.strip())
    assert parsed["seq"] == 1
    assert parsed["function"] == "get_alert"


def test_pretty_format_classifies_success_blocked_failed_and_preserves_file(tmp_path: Path):
    audit_file = tmp_path / "audit.jsonl"
    lines = [
        json.dumps(
            {
                "seq": 1,
                "now": "2026-12-19T10:37:00Z",
                "wall_time": "2026-12-27T12:00:01Z",
                "function": "get_alert",
                "kind": "read",
                "args": {"alert_id": "ALT-7840"},
                "ok": True,
                "result": {"alert_id": "ALT-7840", "status": "firing"},
            }
        ),
        json.dumps(
            {
                "seq": 2,
                "now": "2026-12-19T10:37:00Z",
                "wall_time": "2026-12-27T12:00:02Z",
                "function": "rollback_deployment",
                "kind": "change",
                "args": {
                    "deploy_id": "dep-4505",
                    "approval_id": "APR-0530",
                    "incident_id": "INC-3403",
                    "requested_by": "E1057",
                },
                "ok": False,
                "error": "Production change freeze is active: FRZ-2612. INC-3403 is Sev 2, not Sev 1.",
            }
        ),
        json.dumps(
            {
                "seq": 3,
                "now": "2026-12-19T10:37:00Z",
                "wall_time": "2026-12-27T12:00:03Z",
                "function": "query_metrics",
                "kind": "read",
                "args": {"service": "inventory", "environment": "production"},
                "ok": False,
                "error": "OperationalError: database disk image is malformed",
            }
        ),
        json.dumps(
            {
                "seq": 4,
                "now": "2026-12-19T10:37:00Z",
                "wall_time": "2026-12-27T12:00:04Z",
                "function": "update_incident",
                "kind": "change",
                "args": {"incident_id": "INC-3403", "requested_by": "E1057"},
                "ok": True,
                "result": {"incident_id": "INC-3403", "status": "open", "environment": "production"},
            }
        ),
    ]
    original_content = "\n".join(lines) + "\n"
    audit_file.write_text(original_content, encoding="utf-8")

    buf = io.StringIO()
    rc = audit_view.main(["--pretty", "--file", str(audit_file), "--color"], stream=buf)
    assert rc == 0
    out = buf.getvalue()

    assert "VELDRA - AUDIT REPORT" in out
    assert "EVENT 01 [seq 1] | SUCCESS" in out
    assert "EVENT 02 [seq 2] | BLOCKED" in out
    assert "EVENT 03 [seq 3] | FAILED" in out
    assert "EVENT 04 [seq 4] | SUCCESS" in out
    assert "FRZ-2612" in out
    assert "dep-4505" in out
    assert "APR-0530" in out
    assert "INC-3403" in out
    assert "ALT-7840" in out
    assert "Total Events       : 4" in out
    assert "Successful         : 2" in out
    assert "Policy Blocked     : 1" in out
    assert "Failed             : 1" in out
    # ANSI colors: green for success, red for blocked, yellow for failed
    assert "\033[32m" in out
    assert "\033[31m" in out
    assert "\033[33m" in out
    # Read-only guarantee: file contents unchanged byte-for-byte.
    assert audit_file.read_text(encoding="utf-8") == original_content


def test_empty_and_missing_audit_files_handled_gracefully(tmp_path: Path):
    empty_file = tmp_path / "empty.jsonl"
    empty_file.write_text("", encoding="utf-8")
    buf_empty = io.StringIO()
    assert audit_view.main(["--pretty", "--file", str(empty_file), "--no-color"], stream=buf_empty) == 0
    txt = buf_empty.getvalue()
    assert "(no audit events to display)" in txt
    assert "Total Events       : 0" in txt

    missing = tmp_path / "missing.jsonl"
    buf_missing = io.StringIO()
    assert audit_view.main(["--pretty", "--file", str(missing), "--no-color"], stream=buf_missing) == 0
    assert "Total Events       : 0" in buf_missing.getvalue()


def test_malformed_jsonl_entries_do_not_crash_report(tmp_path: Path):
    audit_file = tmp_path / "mixed.jsonl"
    audit_file.write_text(
        "\n".join(
            [
                "{broken json",
                json.dumps([1, 2, 3]),
                json.dumps(
                    {
                        "seq": 9,
                        "now": "2026-12-19T10:37:00Z",
                        "wall_time": "2026-12-27T12:00:09Z",
                        "function": "get_current_time",
                        "kind": "read",
                        "args": {},
                        "ok": True,
                        "result": {"value": "2026-12-19T10:37:00Z"},
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    buf = io.StringIO()
    assert audit_view.main(["--pretty", "--file", str(audit_file), "--no-color"], stream=buf) == 0
    out = buf.getvalue()
    assert "EVENT 01 [seq 9] | SUCCESS" in out
    assert "WARNING | LINE 1" in out
    assert "WARNING | LINE 2" in out
    assert "Malformed Lines    : 2" in out
    assert "Total Events       : 1" in out


def test_trace_mode_and_changes_only_and_last(tmp_path: Path):
    trace_file = tmp_path / "chat.jsonl"
    trace_file.write_text(
        json.dumps(
            {
                "timestamp": "2026-12-27T12:04:00Z",
                "employee_id": "E1057",
                "tool_calls": [
                    {
                        "name": "get_alert",
                        "arguments": {"alert_id": "ALT-7840"},
                        "ok": True,
                        "result": {"record": {"alert_id": "ALT-7840", "status": "firing"}},
                        "error": None,
                    },
                    {
                        "name": "rollback_deployment",
                        "arguments": {"deploy_id": "dep-4505", "approval_id": "APR-0530", "incident_id": "INC-3403"},
                        "ok": False,
                        "result": None,
                        "error": "Error executing tool rollback_deployment: Production change freeze is active: FRZ-2612. INC-3403 is Sev 2, not Sev 1.",
                    },
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    buf = io.StringIO()
    assert audit_view.main(["--pretty", "--trace", str(trace_file), "--changes-only", "--no-color"], stream=buf) == 0
    out = buf.getvalue()
    assert "VELDRA - TRACE AUDIT REPORT" in out
    assert "get_alert" not in out
    assert "EVENT 01 | BLOCKED" in out
    assert "FRZ-2612" in out
    assert "Policy Blocked     : 1" in out
