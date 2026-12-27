"""Formatting, secret redaction, and plain-language error helpers for the terminal UI."""
from __future__ import annotations

import json
import re
from typing import Any

from agent.tracing import _SECRET_KEY_RE, _redact_text

_HEX_FINGERPRINT_RE = re.compile(r"\b(key_fingerprint['\"]?\s*[:=]\s*['\"]?)[0-9a-f]{8,64}\b", re.IGNORECASE)
_BEARER_SHORT_RE = re.compile(r"(Bearer\s+)\S+", re.IGNORECASE)
_KEY_VAL_RE = re.compile(
    r"((?:api[_-]?key|access[_-]?token|secret|password)\s*[:=]\s*['\"]?)[^\s,'\"\}]+",
    re.IGNORECASE,
)


def redact_display_text(text: object) -> str:
    """Redact API keys, tokens, bearer strings, and fingerprints for terminal display."""
    out = _redact_text(str(text or ""))
    out = _HEX_FINGERPRINT_RE.sub(r"\1[REDACTED]", out)
    out = _BEARER_SHORT_RE.sub(r"\1[REDACTED]", out)
    out = _KEY_VAL_RE.sub(r"\1[REDACTED]", out)
    return out


def redact_display_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(k): ("[REDACTED]" if (_SECRET_KEY_RE.search(str(k)) or "fingerprint" in str(k).lower()) else redact_display_value(v))
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact_display_value(v) for v in value]
    if isinstance(value, str):
        return redact_display_text(value)
    if value is None or isinstance(value, (int, float, bool)):
        return value
    return redact_display_text(value)


def format_model_name(model_id: str | None) -> str:
    """Format a model identifier cleanly without inventing unknown names."""
    raw = str(model_id or "").strip()
    if not raw:
        return "Unconfigured"
    return raw


def format_tool_args(args: Any, *, max_len: int = 72) -> str:
    """Return a concise, secret-redacted single-line summary of tool arguments."""
    if not args:
        return ""
    safe = redact_display_value(args)
    if isinstance(safe, dict):
        parts: list[str] = []
        for k, v in safe.items():
            if v is None or v == "":
                continue
            if isinstance(v, str):
                short = v if len(v) <= 28 else v[:25] + "..."
                parts.append(f"{k}={short}")
            elif isinstance(v, (int, float, bool)):
                parts.append(f"{k}={v}")
            else:
                encoded = json.dumps(v, ensure_ascii=False, default=str)
                short = encoded if len(encoded) <= 24 else encoded[:21] + "..."
                parts.append(f"{k}={short}")
        joined = ", ".join(parts)
    else:
        joined = redact_display_text(safe)
    return joined if len(joined) <= max_len else joined[: max_len - 3] + "..."


def classify_error(exc: Exception) -> tuple[str, str, str]:
    """Return ``(title, message, hint)`` in plain, redacted language for any CLI error."""
    cls = type(exc).__name__
    msg = redact_display_text(exc)
    low = msg.lower()

    if cls == "MissingCredentialsError":
        return (
            "GEMINI CREDENTIALS MISSING",
            msg,
            "Configure GEMINI_API_KEY (or GEMINI_API_KEY_1..4) in your local .env file and retry.",
        )
    if cls == "AllProjectsUnavailableError" or ("quota" in low and ("exhaust" in low or "429" in low)):
        return (
            "GEMINI QUOTA EXHAUSTED",
            msg,
            "Wait for the provider reset window, or add another Gemini project key in .env.",
        )
    if any(tok in low for tok in ("connecterror", "name or service not known", "network", "dns", "connection refused")):
        return (
            "NETWORK ERROR",
            msg,
            "Check your internet connection and DNS settings, then retry the question.",
        )
    if "timeout" in low or cls in {"TimeoutError", "ReadTimeout"}:
        return (
            "REQUEST TIMED OUT",
            msg,
            "Timed-out mutating operations are never auto-retried. Check incident state before repeating.",
        )
    if "mcp" in low or "stdio" in low:
        return (
            "MCP CONNECTION ERROR",
            msg,
            "Verify `python -m server` runs cleanly inside the active virtual environment.",
        )
    return (
        f"ERROR ({cls})",
        msg,
        "Check `traces/` for turn details or run `status` to inspect current configuration.",
    )
