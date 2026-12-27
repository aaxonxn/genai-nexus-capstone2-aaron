"""Structured JSONL conversation tracing stored under gitignored `traces/`.

Captures session ID, employee ID, user and assistant messages, tool calls,
arguments, results, execution durations, errors, and UTC timestamps.
Redacts secret-like fields and never crashes agent execution on I/O errors.
"""
from __future__ import annotations

import datetime as _dt
import json
import logging
import re
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRACES_DIR = REPO_ROOT / "traces"

_SECRET_KEY_RE = re.compile(r"(api[_-]?key|token|secret|password|authorization)", re.IGNORECASE)
_SECRET_VALUE_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"AQ\.[0-9A-Za-z._-]{20,}"),
    re.compile(r"(Bearer\s+)[A-Za-z0-9._\-~+/]+=*", re.IGNORECASE),
    re.compile(r"([?&](?:api_?key|key|access_token)=)[^&\s'\"]+", re.IGNORECASE),
    re.compile(r"(GEMINI_API_KEY(?:_[1-4])?\s*=\s*)[^\s'\"\\]+", re.IGNORECASE),
)


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _safe_filename(session_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(session_id).strip())
    return cleaned or "session"


def _redact_text(text: str) -> str:
    out = text
    for pattern in _SECRET_VALUE_PATTERNS:
        if pattern.groups:
            out = pattern.sub(r"\1[REDACTED]", out)
        else:
            out = pattern.sub("[REDACTED]", out)
    return out


def _redact(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(k): ("[REDACTED]" if _SECRET_KEY_RE.search(str(k)) else _redact(v))
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_redact(v) for v in value]
    if isinstance(value, str):
        return _redact_text(value)
    if value is None or isinstance(value, (int, float, bool)):
        return value
    return _redact_text(str(value))


class TraceWriter:
    """Append-only JSONL trace writer for a single conversation session."""

    def __init__(
        self,
        session_id: str,
        *,
        traces_dir: Path | None = None,
    ) -> None:
        self.session_id = str(session_id)
        self.traces_dir = Path(traces_dir) if traces_dir is not None else DEFAULT_TRACES_DIR
        self.path = self.traces_dir / f"{_safe_filename(self.session_id)}.jsonl"

    def record_turn(
        self,
        *,
        turn_index: int,
        user_id: str,
        user_message: str,
        assistant_message: str,
        tool_calls: list[dict[str, Any]],
        duration_ms: float,
        errors: list[str] | None = None,
        model: str | None = None,
        stop_reason: str | None = None,
        policy_nudge_sent: bool = False,
        policy_nudges: list[str] | None = None,
        unfulfilled_obligations: list[str] | None = None,
        unverified_action_claims: list[str] | None = None,
        action_summary: dict[str, Any] | None = None,
        evidence_report: dict[str, Any] | None = None,
    ) -> bool:
        """Append one conversation turn record. Returns False if writing fails."""
        record = {
            "timestamp": _utc_now(),
            "session_id": self.session_id,
            "turn_index": int(turn_index),
            "employee_id": str(user_id).strip().upper(),
            "user_message": _redact_text(str(user_message)),
            "assistant_message": _redact_text(str(assistant_message)),
            "tool_calls": [
                {
                    "name": tc.get("name"),
                    "arguments": _redact(tc.get("arguments")),
                    "ok": bool(tc.get("ok")),
                    "result": _redact(tc.get("result")),
                    "error": _redact_text(str(tc.get("error"))) if tc.get("error") is not None else None,
                    "duration_ms": tc.get("duration_ms"),
                }
                for tc in tool_calls
            ],
            "duration_ms": round(float(duration_ms), 2),
            "errors": [_redact_text(str(e)) for e in (errors or [])],
            "model": model,
            "stop_reason": stop_reason,
            "policy_nudge_sent": bool(policy_nudge_sent),
            "policy_nudges": [_redact_text(str(n)) for n in (policy_nudges or [])],
            "unfulfilled_obligations": [
                _redact_text(str(item)) for item in (unfulfilled_obligations or [])
            ],
            "unverified_action_claims": [
                _redact_text(str(item)) for item in (unverified_action_claims or [])
            ],
            "action_summary": _redact(action_summary) if action_summary is not None else None,
            "evidence_report": _redact(evidence_report) if evidence_report is not None else None,
        }
        try:
            self.traces_dir.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            return True
        except Exception as exc:
            logger.warning("Failed to write trace to %s: %s", self.path, exc)
            return False
