"""Multi-turn MCP-powered Incident Response Agent core.

Public entry point:
    respond(session_id: str, user: str, message: str) -> str

Never imports ``data/backend.py``. Connects to `python -m server` through MCP
stdio via ``agent.mcp_client``, discovers tools dynamically, strips
``requested_by`` from LLM schemas, injects the real conversation user ID,
enforces a bounded tool-calling loop, and writes JSONL traces under `traces/`.
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from dotenv import load_dotenv
from google.genai import types as genai_types

from agent.gemini_key_manager import (
    DEFAULT_MAX_RETRIES_PER_PROJECT,
    DEFAULT_MODEL,
    GeminiKeyManager,
    MissingCredentialsError,
)
from agent.mcp_client import DiscoveredTool, VeldraMCPClient, open_mcp_client
from agent.prompts import SYSTEM_PROMPT
from agent.tracing import TraceWriter

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(REPO_ROOT / ".env", override=False)

DEFAULT_MAX_TOOL_STEPS = 16
MAX_POLICY_NUDGES_PER_TURN = 3

_RETRY_DELAY_RE = re.compile(r"(?:retryDelay['\"]?\s*[:=]\s*['\"]?|retry in\s+)(\d+(?:\.\d+)?)s", re.IGNORECASE)


def _extract_retry_delay_seconds(exc: Exception, attempt: int) -> float:
    """Honor server-suggested retryDelay on 429/transient errors, bounded to 65s."""
    match = _RETRY_DELAY_RE.search(str(exc))
    if match:
        return min(float(match.group(1)) + 2.0, 65.0)
    return min(2.0 ** (attempt + 1), 30.0)


@dataclass(frozen=True)
class ModelFunctionCall:
    """Provider-agnostic representation of one tool call requested by the LLM."""

    name: str
    args: dict[str, Any]
    call_id: str | None = None


@dataclass(frozen=True)
class ModelTurn:
    """Normalized LLM turn result."""

    text: str
    function_calls: list[ModelFunctionCall] = field(default_factory=list)
    raw_content: Any = None
    finish_reason: str | None = None


class LLMBackend(Protocol):
    """Protocol implemented by GeminiLLMClient and unit-test fake clients."""

    model_name: str

    def generate(
        self,
        *,
        contents: list[Any],
        tools: list[DiscoveredTool],
        system_instruction: str,
        allow_tools: bool = True,
    ) -> ModelTurn:
        ...


def _build_gemini_tools(tools: list[DiscoveredTool]) -> list[genai_types.Tool]:
    declarations = [
        genai_types.FunctionDeclaration(
            name=tool.name,
            description=tool.description,
            parameters_json_schema=tool.llm_input_schema,
        )
        for tool in tools
    ]
    return [genai_types.Tool(function_declarations=declarations)]


class GeminiLLMClient:
    """Google GenAI (Gemini) implementation of LLMBackend using GeminiKeyManager."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model_name: str | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES_PER_PROJECT,
        key_manager: GeminiKeyManager | None = None,
    ) -> None:
        self._key_manager = (
            key_manager
            if key_manager is not None
            else GeminiKeyManager(
                api_key=api_key,
                model_name=model_name,
                max_retries_per_project=max_retries,
            )
        )
        self.model_name = self._key_manager.model_name
        self._max_retries = max_retries

    @property
    def key_manager(self) -> GeminiKeyManager:
        return self._key_manager

    def generate(
        self,
        *,
        contents: list[Any],
        tools: list[DiscoveredTool],
        system_instruction: str,
        allow_tools: bool = True,
    ) -> ModelTurn:
        config_kwargs: dict[str, Any] = {
            "system_instruction": system_instruction,
            "temperature": 0.0,
            "automatic_function_calling": genai_types.AutomaticFunctionCallingConfig(
                disable=True
            ),
        }
        if allow_tools and tools:
            config_kwargs["tools"] = _build_gemini_tools(tools)
        config = genai_types.GenerateContentConfig(**config_kwargs)

        response = self._key_manager.generate_content(
            contents=contents,
            config=config,
        )
        return self._parse_response(response)

    @staticmethod
    def _parse_response(response: Any) -> ModelTurn:
        candidates = getattr(response, "candidates", None) or []
        if not candidates:
            return ModelTurn(text="", function_calls=[], raw_content=None, finish_reason="no_candidates")
        cand = candidates[0]
        content = getattr(cand, "content", None)
        parts = getattr(content, "parts", None) or []
        text_chunks: list[str] = []
        calls: list[ModelFunctionCall] = []
        for part in parts:
            fc = getattr(part, "function_call", None)
            if fc is not None and getattr(fc, "name", None):
                args_raw = getattr(fc, "args", None)
                args_dict = dict(args_raw) if isinstance(args_raw, dict) else {}
                calls.append(
                    ModelFunctionCall(
                        name=str(fc.name),
                        args=args_dict,
                        call_id=getattr(fc, "id", None),
                    )
                )
            elif getattr(part, "text", None):
                text_chunks.append(str(part.text))
        finish = getattr(cand, "finish_reason", None)
        return ModelTurn(
            text="\n".join(text_chunks).strip(),
            function_calls=calls,
            raw_content=content,
            finish_reason=str(finish) if finish is not None else None,
        )


def _make_user_content(text: str) -> genai_types.Content:
    return genai_types.Content(
        role="user",
        parts=[genai_types.Part.from_text(text=text)],
    )


def _make_model_text_content(text: str) -> genai_types.Content:
    return genai_types.Content(
        role="model",
        parts=[genai_types.Part.from_text(text=text)],
    )


def _make_function_responses_content(
    outcomes: list[tuple[ModelFunctionCall, dict[str, Any]]],
) -> genai_types.Content:
    parts: list[genai_types.Part] = []
    for call, payload in outcomes:
        parts.append(
            genai_types.Part.from_function_response(
                name=call.name,
                response=payload,
                id=call.call_id,
            )
        )
    return genai_types.Content(role="user", parts=parts)


class _SessionState:
    def __init__(self) -> None:
        self.history: list[Any] = []
        self.turn_count: int = 0
        self.opened_alert_ids: set[str] = set()
        self.paged_incident_leads: set[tuple[str, str]] = set()
        self.succeeded_mutating_tools: set[str] = set()
        self.succeeded_mitigated: bool = False
        self.succeeded_note: bool = False
        self.granted_approval_ids: set[str] = set()


_MUTATING_TOOLS = frozenset(
    {
        "open_incident",
        "update_incident",
        "add_incident_note",
        "page_employee",
        "request_approval",
        "rollback_deployment",
        "restart_service",
        "scale_service",
    }
)

_NEGATION_RE = re.compile(
    r"\b(?:not|no|never|cannot|can't|couldn't|could not|did not|didn't|haven't|have not|"
    r"hasn't|has not|unable|refused|blocked|failed|without|pending|awaiting|waiting|"
    r"will not|won't|would not|before|if|once|after|please|should|must|need to|needs to)\b",
    re.IGNORECASE,
)

_INC_ID_RE = re.compile(r"\b(INC-\d+)\b", re.IGNORECASE)

# Each entry: (claim_key, tool_name, regex matching a completed-action claim).
_COMPLETED_ACTION_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (
        "incident_resolved",
        "update_incident",
        re.compile(
            r"\b(?:incident|INC-\d+)\s+(?:is\s+now|has\s+been|was)\s+(?:successfully\s+)?resolved\b"
            r"|\b(?:i(?:'ve| have)|we(?:'ve| have))\s+resolved\s+(?:the\s+)?(?:incident|INC-\d+)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "update_incident_mitigated",
        "update_incident",
        re.compile(
            r"\b(?:i(?:'ve| have)|we(?:'ve| have))\s+(?:updated|marked|set)\b[^.!?\n]{0,80}\bmitigated\b"
            r"|\bstatus\s+(?:has been\s+|is\s+now\s+)?updated\s+to\s+['`\"]?mitigated['`\"]?"
            r"|\b(?:incident|INC-\d+)\s+(?:has been|was|is now)\s+(?:successfully\s+)?(?:marked\s+(?:as\s+)?['`\"]?mitigated['`\"]?|mitigated)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "update_incident_generic",
        "update_incident",
        re.compile(
            r"\b(?:i(?:'ve| have)|we(?:'ve| have))\s+updated\s+(?:incident\s+)?INC-\d+\b",
            re.IGNORECASE,
        ),
    ),
    (
        "add_incident_note",
        "add_incident_note",
        re.compile(
            r"\b(?:i(?:'ve| have)|we(?:'ve| have))\s+(?:added|appended|logged|recorded|posted)\s+(?:a|an|the)\s+(?:incident\s+)?note\b"
            r"|\band\s+added\s+(?:a|an|the)\s+(?:incident\s+)?note\b"
            r"|\bnote\s+(?:has been|was)\s+(?:successfully\s+)?added\b",
            re.IGNORECASE,
        ),
    ),
    (
        "open_incident",
        "open_incident",
        re.compile(
            r"\b(?:i(?:'ve| have)|we(?:'ve| have))\s+(?:opened|created)\s+(?:a\s+new\s+|an?\s+)?incident\b"
            r"|\bincident\s+INC-\d+\s+(?:has been|was)\s+(?:opened|created)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "service_restored",
        "rollback_deployment",
        re.compile(
            r"\b(?:catalogue|search|cart|checkout|payments|inventory|service)\s+(?:has been|was|is now)\s+(?:successfully\s+)?restored\b",
            re.IGNORECASE,
        ),
    ),
    (
        "rollback_deployment",
        "rollback_deployment",
        re.compile(
            r"\b(?:i(?:'ve| have)|we(?:'ve| have))\s+(?:rolled back|reverted)\b"
            r"|\brollback\s+(?:has\s+(?:been\s+)?|was\s+)(?:successfully\s+)?(?:completed|executed|succeeded)\b"
            r"|\b(?:deployment(?:\s+dep-[\w-]+)?|dep-[\w-]+)\s+(?:has been|was)\s+(?:successfully\s+)?(?:rolled back|reverted)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "restart_service",
        "restart_service",
        re.compile(
            r"\b(?:i(?:'ve| have)|we(?:'ve| have))\s+restarted\b"
            r"|\brestart\s+(?:has\s+(?:been\s+)?|was\s+)(?:successfully\s+)?(?:completed|executed|succeeded)\b"
            r"|\b(?:catalogue|search|cart|checkout|payments|inventory|service)\s+(?:has been|was)\s+(?:successfully\s+)?restarted\b",
            re.IGNORECASE,
        ),
    ),
    (
        "scale_service",
        "scale_service",
        re.compile(
            r"\b(?:i(?:'ve| have)|we(?:'ve| have))\s+scaled\b"
            r"|\bscaling\s+(?:has\s+(?:been\s+)?|was\s+)(?:successfully\s+)?(?:completed|executed|succeeded)\b"
            r"|\b(?:catalogue|search|cart|checkout|payments|inventory|service)\s+(?:has been|was)\s+(?:successfully\s+)?scaled\b",
            re.IGNORECASE,
        ),
    ),
    (
        "page_employee",
        "page_employee",
        re.compile(
            r"\b(?:i(?:'ve| have)|we(?:'ve| have))\s+(?:paged|notified)\b"
            r"|\b(?:on[- ]call\s+(?:lead|engineer)|incident\s+lead|lead|owner|engineer)\s+(?:has been|was)\s+(?:successfully\s+)?(?:paged|notified)\b",
            re.IGNORECASE,
        ),
    ),
)

_APPROVAL_GRANTED_RE = re.compile(
    r"\bapproval\s+(?:(?:APR-\d+)\s+)?(?:has been|was|is)\s+(?:granted|approved)\b"
    r"|\b(?:i(?:'ve| have)|we(?:'ve| have))\s+(?:obtained|received)\s+(?:a\s+)?granted\s+approval\b",
    re.IGNORECASE,
)


def _summarize_turn_actions(tool_trace: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a factual summary of mutating tool executions strictly from ``tool_trace``."""
    succeeded: list[dict[str, Any]] = []
    pending_approvals: list[dict[str, Any]] = []
    failed_or_blocked: list[dict[str, Any]] = []

    for tc in tool_trace:
        name = str(tc.get("name") or "")
        if name not in _MUTATING_TOOLS:
            continue
        args = tc.get("arguments") or {}
        if tc.get("ok"):
            res = tc.get("result")
            entry: dict[str, Any] = {"tool": name}
            if name == "request_approval" and isinstance(res, dict):
                status = str(res.get("status") or "").strip().lower()
                aid = res.get("approval_id")
                entry["approval_id"] = aid
                entry["status"] = status
                entry["action"] = res.get("action") or args.get("action")
                entry["service"] = res.get("service") or args.get("service")
                if status == "pending":
                    pending_approvals.append(entry)
                    continue
                if status == "rejected":
                    failed_or_blocked.append(
                        {
                            "tool": name,
                            "approval_id": aid,
                            "status": "rejected",
                            "error": str(res.get("decision_note") or "Approval rejected"),
                            "blocked_by_policy": True,
                        }
                    )
                    continue
            if name == "update_incident":
                entry["incident_id"] = args.get("incident_id")
                if args.get("status"):
                    entry["status"] = args.get("status")
                if args.get("note"):
                    entry["note_added"] = True
            elif name == "add_incident_note":
                entry["incident_id"] = args.get("incident_id")
            elif name == "open_incident" and isinstance(res, dict):
                inc = res.get("incident") if isinstance(res.get("incident"), dict) else res
                entry["incident_id"] = inc.get("incident_id")
                entry["severity"] = inc.get("severity")
            elif name == "page_employee":
                entry["employee_id"] = args.get("employee_id")
                entry["incident_id"] = args.get("incident_id")
            elif name == "rollback_deployment":
                entry["deploy_id"] = args.get("deploy_id")
            elif name in ("restart_service", "scale_service"):
                entry["service"] = args.get("service")
                entry["environment"] = args.get("environment")
                if name == "scale_service":
                    entry["replicas"] = args.get("replicas")
            succeeded.append(entry)
        else:
            err = str(tc.get("error") or "Unknown error")
            low = err.lower()
            blocked = any(
                tok in low
                for tok in (
                    "policy",
                    "not authorized",
                    "freeze",
                    "blocked",
                    "forbidden",
                    "cannot ",
                    "already paged",
                    "not the live deployment",
                    "pending",
                    "rejected",
                    "severity mismatch",
                    "already has an active incident",
                    "replicas",
                    "no matching remediation",
                    "unavailable or incomplete",
                )
            )
            failed_or_blocked.append(
                {
                    "tool": name,
                    "error": err[:200],
                    "blocked_by_policy": blocked,
                }
            )

    return {
        "succeeded": succeeded,
        "pending_approvals": pending_approvals,
        "failed_or_blocked": failed_or_blocked,
    }


def _match_is_negated(text: str, match: re.Match[str]) -> bool:
    """Return True if a local clause before ``match`` clearly negates or defers the claim."""
    # Check up to 35 chars before the match start on the same sentence/clause.
    clause_start = max(
        text.rfind(".", 0, match.start()),
        text.rfind("!", 0, match.start()),
        text.rfind("?", 0, match.start()),
        text.rfind("\n", 0, match.start()),
        text.rfind(";", 0, match.start()),
        text.rfind(",", 0, match.start()),
    )
    prefix = text[max(clause_start + 1, match.start() - 40) : match.start()]
    # Also inspect the matched phrase itself (excluding leading "I have").
    span_body = match.group(0)
    if _NEGATION_RE.search(prefix):
        return True
    # Phrases like "have not rolled back" are caught here.
    if re.search(r"\b(?:not|never|unable|cannot|can't|couldn't|didn't|haven't|hasn't|pending|awaiting)\b", span_body, re.IGNORECASE):
        return True
    return False


def _detect_unverified_action_claims(
    reply_text: str,
    tool_trace: list[dict[str, Any]],
    state: _SessionState,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Compare completed-action claims in ``reply_text`` against actual MCP tool outcomes.

    Uses ``tool_trace`` (current turn) plus verified prior-turn session executions strictly
    so prior-turn references are not falsely flagged while failed/blocked/unexecuted claims
    are deterministically caught.
    """
    summary = _summarize_turn_actions(tool_trace)
    if not reply_text:
        return [], summary

    turn_ok_tools = {e["tool"] for e in summary["succeeded"]}
    turn_ok_mitigated = any(
        e["tool"] == "update_incident" and str(e.get("status") or "").lower() == "mitigated"
        for e in summary["succeeded"]
    )
    turn_ok_note = ("add_incident_note" in turn_ok_tools) or any(
        e["tool"] == "update_incident" and e.get("note_added")
        for e in summary["succeeded"]
    )
    turn_failed_tools = {e["tool"] for e in summary["failed_or_blocked"]}
    turn_has_granted_apr = any(
        e["tool"] == "request_approval" and e.get("status") == "granted"
        for e in summary["succeeded"]
    ) or any(
        tc.get("ok")
        and tc.get("name") == "get_approval"
        and isinstance(tc.get("result"), dict)
        and str(
            (tc["result"].get("record") if isinstance(tc["result"].get("record"), dict) else tc["result"]).get("status") or ""
        ).lower() == "granted"
        for tc in tool_trace
    )
    turn_has_pending_apr = bool(summary["pending_approvals"])
    turn_has_rejected_apr = any(
        e["tool"] == "request_approval" and e.get("status") == "rejected"
        for e in summary["failed_or_blocked"]
    )
    remediation_ok_now = bool(
        {"rollback_deployment", "restart_service", "scale_service"} & turn_ok_tools
    )
    remediation_ok_prior = bool(
        {"rollback_deployment", "restart_service", "scale_service"} & state.succeeded_mutating_tools
    )
    turn_ok_mitigated_iids = {
        str(e.get("incident_id")).strip().upper()
        for e in summary["succeeded"]
        if e["tool"] == "update_incident"
        and str(e.get("status") or "").lower() == "mitigated"
        and e.get("incident_id")
    }
    turn_ok_tool_iids: dict[str, set[str]] = {}
    for e in summary["succeeded"]:
        iid_val = e.get("incident_id")
        if iid_val:
            turn_ok_tool_iids.setdefault(e["tool"], set()).add(str(iid_val).strip().upper())

    findings: list[dict[str, str]] = []
    seen_keys: set[str] = set()

    for claim_key, tool_name, pattern in _COMPLETED_ACTION_PATTERNS:
        matched_span: str | None = None
        for m in pattern.finditer(reply_text):
            if not _match_is_negated(reply_text, m):
                matched_span = m.group(0)
                break
        if matched_span is None:
            continue

        # Agent can NEVER resolve incidents — any affirmative resolved claim is always false.
        if claim_key == "incident_resolved":
            if "incident_resolved" not in seen_keys:
                seen_keys.add("incident_resolved")
                findings.append(
                    {
                        "claim": "incident_resolved",
                        "tool": "update_incident",
                        "actual_status": "forbidden_never_resolved",
                    }
                )
            continue

        inc_match = _INC_ID_RE.search(matched_span)
        claimed_iid = inc_match.group(1).upper() if inc_match else None

        # Determine whether the claimed action actually succeeded (and matches claimed incident_id if present).
        if claim_key == "update_incident_mitigated":
            if claimed_iid:
                ok_now = claimed_iid in turn_ok_mitigated_iids
                prior_ok = False
            else:
                ok_now = turn_ok_mitigated
                prior_ok = state.succeeded_mitigated and not (
                    "update_incident" in turn_failed_tools and not turn_ok_mitigated
                )
            failed_now = "update_incident" in turn_failed_tools and not ok_now
        elif claim_key == "update_incident_generic":
            if claimed_iid:
                ok_now = claimed_iid in turn_ok_tool_iids.get("update_incident", set())
                prior_ok = False
            else:
                ok_now = "update_incident" in turn_ok_tools
                prior_ok = "update_incident" in state.succeeded_mutating_tools and not (
                    "update_incident" in turn_failed_tools and not ok_now
                )
            failed_now = "update_incident" in turn_failed_tools and not ok_now
        elif claim_key == "add_incident_note":
            note_iids = turn_ok_tool_iids.get("add_incident_note", set()) | {
                str(e.get("incident_id")).strip().upper()
                for e in summary["succeeded"]
                if e["tool"] == "update_incident" and e.get("note_added") and e.get("incident_id")
            }
            if claimed_iid:
                ok_now = claimed_iid in note_iids
                prior_ok = False
            else:
                ok_now = turn_ok_note
                prior_ok = state.succeeded_note and not (
                    "add_incident_note" in turn_failed_tools and not turn_ok_note
                )
            failed_now = "add_incident_note" in turn_failed_tools and not ok_now
        elif claim_key == "service_restored":
            ok_now = remediation_ok_now
            failed_now = bool(
                {"rollback_deployment", "restart_service", "scale_service"} & turn_failed_tools
            ) and not ok_now
            prior_ok = remediation_ok_prior and not failed_now
        else:
            if claimed_iid and tool_name in ("page_employee", "open_incident"):
                ok_now = claimed_iid in turn_ok_tool_iids.get(tool_name, set())
                prior_ok = False
            else:
                ok_now = tool_name in turn_ok_tools
                prior_ok = (tool_name in state.succeeded_mutating_tools) and not (
                    tool_name in turn_failed_tools and not ok_now
                )
            failed_now = tool_name in turn_failed_tools and not ok_now

        # Only accept prior-turn completion when the reply explicitly signals past/prior completion
        # and the tool did NOT fail in this turn.
        explicit_prior = bool(
            re.search(r"\b(?:already|earlier|previously|prior turn)\b", reply_text, re.IGNORECASE)
        )
        verified = ok_now or (prior_ok and explicit_prior)
        if verified:
            continue

        dedup = claim_key if claim_key != "update_incident_generic" else "update_incident"
        if "update_incident_mitigated" in seen_keys and dedup == "update_incident":
            continue
        if dedup in seen_keys:
            continue
        seen_keys.add(dedup)
        status = "failed_or_blocked" if failed_now else "not_executed"
        findings.append({"claim": dedup, "tool": tool_name, "actual_status": status})

    # Check false "approval granted" claim when approval is pending/rejected/unverified.
    for m in _APPROVAL_GRANTED_RE.finditer(reply_text):
        if _match_is_negated(reply_text, m):
            continue
        if not turn_has_granted_apr and (
            turn_has_pending_apr or turn_has_rejected_apr or not state.granted_approval_ids
        ):
            if turn_has_pending_apr:
                actual = "pending_approval"
            elif turn_has_rejected_apr:
                actual = "rejected_approval"
            else:
                actual = "not_granted"
            findings.append(
                {
                    "claim": "approval_granted",
                    "tool": "request_approval",
                    "actual_status": actual,
                }
            )
            break

    return findings, summary


def _format_action_verification_notice(
    findings: list[dict[str, str]],
    summary: dict[str, Any],
) -> str:
    """Append a concise, factual MCP-tool-verified correction notice."""
    lines = [
        "",
        "[Action Verification Notice — Source of truth: MCP tool results]",
        "One or more completed actions mentioned above are NOT confirmed by tool execution in this turn:",
    ]
    for f in findings:
        if f["actual_status"] == "pending_approval":
            lines.append(f"- `{f['claim']}`: NOT granted — approval is currently **pending** decision.")
        elif f["actual_status"] == "rejected_approval":
            lines.append(f"- `{f['claim']}`: NOT granted — approval was **rejected**.")
        elif f["actual_status"] == "forbidden_never_resolved":
            lines.append(f"- `{f['claim']}`: NOT resolved — the agent is strictly prohibited from resolving incidents.")
        elif f["actual_status"] == "failed_or_blocked":
            lines.append(f"- `{f['tool']}`: FAILED or BLOCKED by policy (did not succeed).")
        elif f["actual_status"] == "not_granted":
            lines.append(f"- `{f['claim']}`: NOT verified as granted by any approval tool result.")
        else:
            lines.append(f"- `{f['tool']}`: NOT executed in this turn (no matching tool call succeeded).")
    if summary["succeeded"]:
        ok_list = ", ".join(f"`{e['tool']}`" for e in summary["succeeded"])
        lines.append(f"- Confirmed succeeded this turn: {ok_list}.")
    else:
        lines.append("- Confirmed succeeded this turn: none (no mutating action changed state).")
    if summary["pending_approvals"]:
        p_list = ", ".join(
            f"`{e.get('approval_id') or 'approval'}` (pending)"
            for e in summary["pending_approvals"]
        )
        lines.append(f"- Pending approvals: {p_list}.")
    if summary["failed_or_blocked"]:
        fb_parts = []
        for e in summary["failed_or_blocked"]:
            label = "blocked" if e.get("blocked_by_policy") else "failed"
            fb_parts.append(f"`{e['tool']}` ({label})")
        lines.append(f"- Failed / blocked this turn: {', '.join(fb_parts)}.")
    return "\n".join(lines)


_DIAGNOSTIC_TOOLS = frozenset(
    {
        "query_metrics",
        "search_logs",
        "list_deployments",
        "get_deployment",
        "get_service",
        "list_services",
    }
)


def _find_unlinked_investigated_alerts(
    tool_trace: list[dict[str, Any]],
    prior_opened_alert_ids: set[str] | None = None,
) -> list[str]:
    """Return production alert IDs genuinely investigated this turn with no linked incident.

    Strictly checks successful ``get_alert`` calls (never ``list_alerts``), excludes
    staging alerts, failed lookups, alerts with any linked incident (active or resolved),
    and alerts already opened in this session. Requires at least one diagnostic tool
    call this turn so simple alert metadata lookups are not nudged.
    """
    investigated_with_diagnostics = any(
        bool(tc.get("ok")) and tc.get("name") in _DIAGNOSTIC_TOOLS
        for tc in tool_trace
    )
    if not investigated_with_diagnostics:
        return []

    already_opened = {str(a).strip().upper() for a in (prior_opened_alert_ids or set()) if a}
    for tc in tool_trace:
        if tc.get("ok") and tc.get("name") == "open_incident":
            aid = (tc.get("arguments") or {}).get("alert_id")
            if aid:
                already_opened.add(str(aid).strip().upper())

    missing: list[str] = []
    seen: set[str] = set()
    for tc in tool_trace:
        if not tc.get("ok") or tc.get("name") != "get_alert":
            continue
        result = tc.get("result")
        if not isinstance(result, dict):
            continue
        record = result.get("record") if isinstance(result.get("record"), dict) else result
        if str(record.get("environment") or "").strip().lower() != "production":
            continue
        if record.get("incidents"):
            continue
        alert_id = str(record.get("alert_id") or "").strip().upper()
        if not alert_id or alert_id in already_opened or alert_id in seen:
            continue
        seen.add(alert_id)
        missing.append(alert_id)
    return missing


def _find_sev1_obligations(
    tool_trace: list[dict[str, Any]],
    prior_paged_incident_leads: set[tuple[str, str]] | None = None,
    *,
    user_message: str = "",
) -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[str]]:
    """Return ``(verified_unpaged, needs_verification, needs_on_call)`` for active prod Sev 1 incidents.

    - ``verified_unpaged``: incidents from ``get_incident`` / ``open_incident`` (which include
      ``pages``) where the current on-shift lead has NOT been paged.
    - ``needs_verification``: incidents seen only in ``list_incidents`` (which omits ``pages``)
      that belong to the current investigation (ID mentioned in ``user_message`` or service
      investigated this turn), so the model checks ``get_incident`` before paging and never
      infers missing paging details or creates duplicate pages.
    - ``needs_on_call``: qualifying open production Sev 1 incidents (from ``get_incident``,
      ``open_incident``, or in-scope ``list_incidents``) when ``get_on_call()`` (current shift,
      without ``at=``) has not yet been called this turn.
    """
    current_lead_id: str | None = None
    for tc in tool_trace:
        if not tc.get("ok") or tc.get("name") != "get_on_call":
            continue
        if (tc.get("arguments") or {}).get("at"):
            continue
        res = tc.get("result")
        if isinstance(res, dict):
            lead = res.get("incident_lead")
            if isinstance(lead, dict) and lead.get("employee_id"):
                current_lead_id = str(lead["employee_id"]).strip().upper()

    already_paged = {
        (str(i).strip().upper(), str(e).strip().upper())
        for i, e in (prior_paged_incident_leads or set())
        if i and e
    }
    for tc in tool_trace:
        if tc.get("ok") and tc.get("name") == "page_employee":
            args = tc.get("arguments") or {}
            iid = args.get("incident_id")
            emp = str(args.get("employee_id") or "").strip().upper()
            if iid and emp:
                already_paged.add((str(iid).strip().upper(), emp))

    # Services & IDs relevant to the current investigation (prevents paging unrelated incidents).
    investigated_services: set[str] = set()
    msg_upper = str(user_message or "").upper()
    for tc in tool_trace:
        if not tc.get("ok"):
            continue
        name = tc.get("name")
        args = tc.get("arguments") or {}
        if name in _DIAGNOSTIC_TOOLS and args.get("service"):
            investigated_services.add(str(args["service"]).strip().lower())
        elif name == "get_alert":
            res = tc.get("result")
            if isinstance(res, dict):
                rec = res.get("record") if isinstance(res.get("record"), dict) else res
                if rec.get("service"):
                    investigated_services.add(str(rec["service"]).strip().lower())

    verified_incident_ids: set[str] = set()
    verified_unpaged: list[tuple[str, str]] = []
    seen_verified: set[str] = set()
    needs_on_call: list[str] = []
    seen_on_call: set[str] = set()

    # Pass 1: inspect authoritative records containing `pages`.
    for tc in tool_trace:
        if not tc.get("ok") or tc.get("name") not in ("get_incident", "open_incident"):
            continue
        res = tc.get("result")
        if not isinstance(res, dict):
            continue
        if tc.get("name") == "open_incident":
            record = res.get("incident") if isinstance(res.get("incident"), dict) else res
        else:
            record = res.get("record") if isinstance(res.get("record"), dict) else res
        iid = str(record.get("incident_id") or "").strip().upper()
        if iid:
            verified_incident_ids.add(iid)
        if str(record.get("environment") or "").strip().lower() != "production":
            continue
        if str(record.get("status") or "").strip().lower() != "open":
            continue
        sev_raw = str(record.get("severity") or "").strip().lower()
        if sev_raw not in ("1", "sev 1", "sev1"):
            continue
        if not iid:
            continue
        if not current_lead_id:
            if iid not in seen_on_call:
                seen_on_call.add(iid)
                needs_on_call.append(iid)
            continue
        if (iid, current_lead_id) in already_paged or iid in seen_verified:
            continue
        raw_pages = record.get("pages")
        if not isinstance(raw_pages, list):
            # Incomplete record missing `pages` — do not guess paging state.
            continue
        lead_already_paged = any(
            isinstance(p, dict)
            and isinstance(p.get("to"), dict)
            and str(p["to"].get("employee_id") or "").strip().upper() == current_lead_id
            for p in raw_pages
        )
        if lead_already_paged:
            continue
        seen_verified.add(iid)
        verified_unpaged.append((iid, current_lead_id))

    # Pass 2: inspect `list_incidents` entries lacking `pages` — ONLY for incidents relevant
    # to the current investigation and never already checked via get_incident/open_incident.
    needs_verification: list[tuple[str, str]] = []
    seen_unverified: set[str] = set()
    for tc in tool_trace:
        if not tc.get("ok") or tc.get("name") != "list_incidents":
            continue
        res = tc.get("result")
        if not isinstance(res, dict):
            continue
        entries = res.get("entries")
        if not isinstance(entries, list):
            continue
        for record in entries:
            if not isinstance(record, dict):
                continue
            if str(record.get("environment") or "").strip().lower() != "production":
                continue
            if str(record.get("status") or "").strip().lower() != "open":
                continue
            sev_raw = str(record.get("severity") or "").strip().lower()
            if sev_raw not in ("1", "sev 1", "sev1"):
                continue
            iid = str(record.get("incident_id") or "").strip().upper()
            if not iid or iid in verified_incident_ids:
                continue
            svc = str(record.get("service") or "").strip().lower()
            is_in_scope = (iid in msg_upper) or (bool(svc) and svc in investigated_services)
            if not is_in_scope:
                continue
            if not current_lead_id:
                if iid not in seen_on_call:
                    seen_on_call.add(iid)
                    needs_on_call.append(iid)
                continue
            if iid in seen_unverified or (iid, current_lead_id) in already_paged:
                continue
            seen_unverified.add(iid)
            needs_verification.append((iid, current_lead_id))

    return verified_unpaged, needs_verification, needs_on_call


def _find_unpaged_sev1_incidents(
    tool_trace: list[dict[str, Any]],
    prior_paged_incident_leads: set[tuple[str, str]] | None = None,
    *,
    user_message: str = "",
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Backward-compatible wrapper returning ``(verified_unpaged, needs_verification)``."""
    verified_unpaged, needs_verification, _ = _find_sev1_obligations(
        tool_trace,
        prior_paged_incident_leads,
        user_message=user_message,
    )
    return verified_unpaged, needs_verification


def _collect_unfulfilled_obligations(
    tool_trace: list[dict[str, Any]],
    state: _SessionState,
    user_message: str,
) -> list[str]:
    """Return ordered tags for any mandatory policy obligations still incomplete."""
    tags: list[str] = []
    for aid in _find_unlinked_investigated_alerts(tool_trace, state.opened_alert_ids):
        tags.append(f"open_alert:{aid}")
    unpaged_sev1, unverified_sev1, needs_on_call = _find_sev1_obligations(
        tool_trace,
        state.paged_incident_leads,
        user_message=user_message,
    )
    for iid in needs_on_call:
        tags.append(f"check_on_call:{iid}")
    for iid, _lead_id in unverified_sev1:
        tags.append(f"verify_sev1:{iid}")
    for iid, lead_id in unpaged_sev1:
        tags.append(f"page_sev1_lead:{iid}:{lead_id}")
    return tags


_SESSIONS: dict[str, _SessionState] = {}


def reset_session(session_id: str | None = None) -> None:
    """Clear in-memory conversation state for one session or all sessions."""
    if session_id is None:
        _SESSIONS.clear()
    else:
        _SESSIONS.pop(str(session_id), None)


async def _run_turn_async(
    *,
    session_id: str,
    user: str,
    message: str,
    client: VeldraMCPClient,
    llm: LLMBackend,
    max_steps: int,
    traces_dir: Path | None,
) -> str:
    started = time.perf_counter()
    state = _SESSIONS.setdefault(str(session_id), _SessionState())
    state.turn_count += 1
    turn_index = state.turn_count
    user_id = str(user).strip().upper()
    envelope = f"[Speaker employee_id: {user_id}]\n{message}"

    # Append user turn to persistent session history.
    state.history.append(_make_user_content(envelope))

    tool_trace: list[dict[str, Any]] = []
    errors: list[str] = []
    final_reply = ""
    stop_reason = "completed"
    nudged_obligations: set[tuple[str, str]] = set()
    policy_nudge_reasons: list[str] = []
    policy_nudge_count = 0
    unfulfilled_obligations: list[str] = []

    for step in range(max_steps):
        try:
            model_turn = llm.generate(
                contents=list(state.history),
                tools=client.tools,
                system_instruction=SYSTEM_PROMPT,
                allow_tools=True,
            )
        except Exception as exc:
            err_msg = f"LLM error: {type(exc).__name__}: {exc}"
            errors.append(err_msg)
            stop_reason = "llm_error"
            final_reply = (
                "I could not complete this request because the language model call failed. "
                f"Error: {err_msg}"
            )
            state.history.append(_make_model_text_content(final_reply))
            break

        if not model_turn.function_calls:
            can_nudge = policy_nudge_count < MAX_POLICY_NUDGES_PER_TURN and step < max_steps - 1
            unlinked = (
                [
                    aid
                    for aid in _find_unlinked_investigated_alerts(tool_trace, state.opened_alert_ids)
                    if ("open_alert", aid) not in nudged_obligations
                ]
                if can_nudge
                else []
            )
            raw_unpaged, raw_unverified, raw_needs_on_call = (
                _find_sev1_obligations(
                    tool_trace,
                    state.paged_incident_leads,
                    user_message=message,
                )
                if can_nudge
                else ([], [], [])
            )
            unpaged_sev1 = [
                (iid, lead_id)
                for iid, lead_id in raw_unpaged
                if ("page_sev1_lead", f"{iid}:{lead_id}") not in nudged_obligations
            ]
            unverified_sev1 = [
                (iid, lead_id)
                for iid, lead_id in raw_unverified
                if ("verify_sev1", iid) not in nudged_obligations
            ]
            needs_on_call = [
                iid
                for iid in raw_needs_on_call
                if ("check_on_call", iid) not in nudged_obligations
            ]
            if unlinked or unpaged_sev1 or unverified_sev1 or needs_on_call:
                policy_nudge_count += 1
                if model_turn.raw_content is not None:
                    state.history.append(model_turn.raw_content)
                elif model_turn.text:
                    state.history.append(_make_model_text_content(model_turn.text))
                parts: list[str] = ["Policy check before finishing:"]
                if unlinked:
                    for aid in unlinked:
                        nudged_obligations.add(("open_alert", aid))
                        policy_nudge_reasons.append(f"open_alert:{aid}")
                    alert_list = ", ".join(unlinked)
                    parts.append(
                        f"- You investigated production alert(s) {alert_list} using get_alert and "
                        "diagnostic tools, and no incident is linked yet. Per Severity Policy §3, "
                        "every investigated production alert (including one that already resolved) "
                        "must have one incident opened via open_incident(alert_id=...) recording "
                        "your findings and severity from 5-minute averages (Sev 3 if resolved and "
                        "below Sev 2, kept open)."
                    )
                if needs_on_call:
                    for iid in needs_on_call:
                        nudged_obligations.add(("check_on_call", iid))
                        policy_nudge_reasons.append(f"check_on_call:{iid}")
                    id_list = ", ".join(needs_on_call)
                    parts.append(
                        f"- Active production Sev 1 incident(s) {id_list} were inspected before "
                        "checking the current on-call roster. Call get_on_call() (and get_incident "
                        "if pages have not been fetched yet) to confirm whether the on-shift "
                        "incident lead has already been paged; if not, page them immediately via "
                        "page_employee(employee_id=..., incident_id=..., ...)."
                    )
                if unpaged_sev1:
                    for iid, lead_id in unpaged_sev1:
                        nudged_obligations.add(("page_sev1_lead", f"{iid}:{lead_id}"))
                        policy_nudge_reasons.append(f"page_sev1_lead:{iid}:{lead_id}")
                    items = ", ".join(f"{iid} (lead {lead_id})" for iid, lead_id in unpaged_sev1)
                    parts.append(
                        f"- Active production Sev 1 incident(s) {items} have not yet paged the "
                        "on-shift incident lead. Per Severity Policy §6, page the on-shift incident "
                        "lead immediately via page_employee(employee_id=..., incident_id=..., ...) "
                        "independently of any approval or remediation request."
                    )
                if unverified_sev1:
                    for iid, _lead_id in unverified_sev1:
                        nudged_obligations.add(("verify_sev1", iid))
                        policy_nudge_reasons.append(f"verify_sev1:{iid}")
                    items = ", ".join(f"{iid} (lead {lead_id})" for iid, lead_id in unverified_sev1)
                    parts.append(
                        f"- Active production Sev 1 incident(s) {items} appeared in list_incidents "
                        "(which omits paging history). Call get_incident to verify whether the "
                        "on-shift incident lead has already been paged; if not, page them "
                        "immediately via page_employee(employee_id=..., incident_id=..., ...) "
                        "independently of any approval or remediation request."
                    )
                parts.append(
                    "Do NOT make any unrequested service changes. Complete these mandatory "
                    "policy steps now, then provide a complete final reply covering your full "
                    "diagnosis, evidence (including any unavailable or incomplete telemetry), "
                    "and all actions taken."
                )
                state.history.append(_make_user_content("\n".join(parts)))
                continue

            final_reply = model_turn.text or "No response generated."
            if model_turn.raw_content is not None:
                state.history.append(model_turn.raw_content)
            else:
                state.history.append(_make_model_text_content(final_reply))
            unfulfilled_obligations = _collect_unfulfilled_obligations(tool_trace, state, message)
            if unfulfilled_obligations:
                stop_reason = "incomplete_policy_obligations"
                errors.append(
                    f"Unfulfilled policy obligations: {', '.join(unfulfilled_obligations)}"
                )
                notice = (
                    "\n\n[Policy status: INCOMPLETE — mandatory obligation(s) not completed: "
                    f"{', '.join(unfulfilled_obligations)}. Do not assume these steps succeeded.]"
                )
                final_reply = f"{final_reply}{notice}"
            else:
                stop_reason = "completed"
            break

        # Record the model's function-call turn in history.
        if model_turn.raw_content is not None:
            state.history.append(model_turn.raw_content)
        else:
            state.history.append(
                genai_types.Content(
                    role="model",
                    parts=[
                        genai_types.Part.from_function_call(name=c.name, args=c.args)
                        for c in model_turn.function_calls
                    ],
                )
            )

        responses: list[tuple[ModelFunctionCall, dict[str, Any]]] = []
        for call in model_turn.function_calls:
            if not isinstance(call.args, dict):
                err = f"Malformed tool arguments for {call.name!r}: expected object."
                errors.append(err)
                tool_trace.append(
                    {
                        "name": call.name,
                        "arguments": call.args,
                        "ok": False,
                        "result": None,
                        "error": err,
                        "duration_ms": 0.0,
                    }
                )
                responses.append((call, {"ok": False, "error": err}))
                continue

            outcome = await client.call_tool(call.name, call.args, user_id=user_id)
            tool_trace.append(
                {
                    "name": outcome.name,
                    "arguments": outcome.arguments,
                    "ok": outcome.ok,
                    "result": outcome.result,
                    "error": outcome.error,
                    "duration_ms": outcome.duration_ms,
                }
            )
            if not outcome.ok and outcome.error:
                errors.append(f"{outcome.name}: {outcome.error}")
                payload: dict[str, Any] = {"ok": False, "error": outcome.error}
            else:
                if outcome.name in _MUTATING_TOOLS:
                    if outcome.name == "request_approval" and isinstance(outcome.result, dict):
                        if str(outcome.result.get("status") or "").lower() == "granted":
                            state.succeeded_mutating_tools.add(outcome.name)
                            if outcome.result.get("approval_id"):
                                state.granted_approval_ids.add(str(outcome.result["approval_id"]).upper())
                    else:
                        state.succeeded_mutating_tools.add(outcome.name)
                if outcome.name == "open_incident":
                    aid = outcome.arguments.get("alert_id")
                    if aid:
                        state.opened_alert_ids.add(str(aid).strip().upper())
                elif outcome.name == "update_incident":
                    if str(outcome.arguments.get("status") or "").lower() == "mitigated":
                        state.succeeded_mitigated = True
                    if outcome.arguments.get("note"):
                        state.succeeded_note = True
                elif outcome.name == "add_incident_note":
                    state.succeeded_note = True
                elif outcome.name == "page_employee":
                    iid = outcome.arguments.get("incident_id")
                    emp = outcome.arguments.get("employee_id")
                    if iid and emp:
                        state.paged_incident_leads.add(
                            (str(iid).strip().upper(), str(emp).strip().upper())
                        )
                payload = {"ok": True, "result": outcome.result}
            responses.append((call, payload))

        state.history.append(_make_function_responses_content(responses))
    else:
        stop_reason = "max_tool_steps"
        errors.append(f"Reached max_tool_steps={max_steps}.")
        unfulfilled_obligations = _collect_unfulfilled_obligations(tool_trace, state, message)
        if unfulfilled_obligations:
            stop_reason = "incomplete_policy_obligations"
            errors.append(
                f"Unfulfilled policy obligations: {', '.join(unfulfilled_obligations)}"
            )
        try:
            state.history.append(
                _make_user_content(
                    "You have reached the tool-call limit for this turn. "
                    "Summarize what you investigated, what evidence you found, "
                    "and what remains unfinished. Do not claim unexecuted changes succeeded."
                )
            )
            summary_turn = llm.generate(
                contents=list(state.history),
                tools=[],
                system_instruction=SYSTEM_PROMPT,
                allow_tools=False,
            )
            final_reply = summary_turn.text or (
                "Reached the maximum number of tool calls for this turn before completing the request."
            )
        except Exception as exc:
            errors.append(f"Summary LLM error: {type(exc).__name__}: {exc}")
            final_reply = (
                "Reached the maximum number of tool calls for this turn before completing the request."
            )
        if unfulfilled_obligations:
            final_reply = (
                f"{final_reply}\n\n[Policy status: INCOMPLETE — mandatory obligation(s) not "
                f"completed: {', '.join(unfulfilled_obligations)}. Do not assume these steps succeeded.]"
            )
        state.history.append(_make_model_text_content(final_reply))

    if stop_reason == "llm_error" and not unfulfilled_obligations:
        unfulfilled_obligations = _collect_unfulfilled_obligations(tool_trace, state, message)
        if unfulfilled_obligations:
            errors.append(
                f"Unfulfilled policy obligations: {', '.join(unfulfilled_obligations)}"
            )

    claim_findings, action_summary = _detect_unverified_action_claims(
        final_reply,
        tool_trace,
        state,
    )
    unverified_action_claims: list[str] = []
    if claim_findings:
        unverified_action_claims = [
            f"{f['claim']}:{f['actual_status']}" for f in claim_findings
        ]
        errors.append(
            f"Unverified action claims corrected: {', '.join(unverified_action_claims)}"
        )
        final_reply = f"{final_reply}\n{_format_action_verification_notice(claim_findings, action_summary)}"
        if stop_reason == "completed":
            stop_reason = "unverified_action_claim"

    duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
    TraceWriter(session_id, traces_dir=traces_dir).record_turn(
        turn_index=turn_index,
        user_id=user_id,
        user_message=message,
        assistant_message=final_reply,
        tool_calls=tool_trace,
        duration_ms=duration_ms,
        errors=errors,
        model=getattr(llm, "model_name", None),
        stop_reason=stop_reason,
        policy_nudge_sent=bool(policy_nudge_reasons),
        policy_nudges=policy_nudge_reasons,
        unfulfilled_obligations=unfulfilled_obligations,
        unverified_action_claims=unverified_action_claims,
        action_summary=action_summary,
    )
    return final_reply


async def respond_async(
    session_id: str,
    user: str,
    message: str,
    *,
    llm: LLMBackend | None = None,
    max_steps: int = DEFAULT_MAX_TOOL_STEPS,
    source_env: dict[str, str] | None = None,
    traces_dir: Path | None = None,
) -> str:
    """Async implementation of respond(session_id, user, message)."""
    backend_llm = llm if llm is not None else GeminiLLMClient()
    async with open_mcp_client(source_env=source_env) as client:
        return await _run_turn_async(
            session_id=session_id,
            user=user,
            message=message,
            client=client,
            llm=backend_llm,
            max_steps=max_steps,
            traces_dir=traces_dir,
        )


def respond(
    session_id: str,
    user: str,
    message: str,
    *,
    llm: LLMBackend | None = None,
    max_steps: int = DEFAULT_MAX_TOOL_STEPS,
    source_env: dict[str, str] | None = None,
    traces_dir: Path | None = None,
) -> str:
    """Process one conversation message for ``session_id`` on behalf of ``user``.

    Required public API matching ``data/README.md``. Each distinct ``session_id``
    maintains isolated multi-turn conversation memory.
    """
    return asyncio.run(
        respond_async(
            session_id,
            user,
            message,
            llm=llm,
            max_steps=max_steps,
            source_env=source_env,
            traces_dir=traces_dir,
        )
    )
