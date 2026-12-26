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


def _find_unpaged_sev1_incidents(
    tool_trace: list[dict[str, Any]],
    prior_paged_incident_leads: set[tuple[str, str]] | None = None,
    *,
    user_message: str = "",
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Return ``(verified_unpaged, needs_verification)`` for active production Sev 1 incidents.

    - ``verified_unpaged``: incidents from ``get_incident`` / ``open_incident`` (which include
      ``pages``) where the current on-shift lead has NOT been paged.
    - ``needs_verification``: incidents seen only in ``list_incidents`` (which omits ``pages``)
      that belong to the current investigation (ID mentioned in ``user_message`` or service
      investigated this turn), so the model checks ``get_incident`` before paging and never
      infers missing paging details or creates duplicate pages.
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
    if not current_lead_id:
        return [], []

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
        if not iid or (iid, current_lead_id) in already_paged or iid in seen_verified:
            continue
        pages = record.get("pages") or []
        lead_already_paged = any(
            isinstance(p, dict)
            and isinstance(p.get("to"), dict)
            and str(p["to"].get("employee_id") or "").strip().upper() == current_lead_id
            for p in pages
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
            if (
                not iid
                or iid in verified_incident_ids
                or iid in seen_unverified
                or (iid, current_lead_id) in already_paged
            ):
                continue
            svc = str(record.get("service") or "").strip().lower()
            is_in_scope = (iid in msg_upper) or (bool(svc) and svc in investigated_services)
            if not is_in_scope:
                continue
            seen_unverified.add(iid)
            needs_verification.append((iid, current_lead_id))

    return verified_unpaged, needs_verification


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
    policy_nudge_sent = False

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
            unlinked = (
                _find_unlinked_investigated_alerts(tool_trace, state.opened_alert_ids)
                if not policy_nudge_sent and step < max_steps - 1
                else []
            )
            unpaged_sev1, unverified_sev1 = (
                _find_unpaged_sev1_incidents(
                    tool_trace,
                    state.paged_incident_leads,
                    user_message=message,
                )
                if not policy_nudge_sent and step < max_steps - 1
                else ([], [])
            )
            if unlinked or unpaged_sev1 or unverified_sev1:
                policy_nudge_sent = True
                if model_turn.raw_content is not None:
                    state.history.append(model_turn.raw_content)
                elif model_turn.text:
                    state.history.append(_make_model_text_content(model_turn.text))
                parts: list[str] = ["Policy check before finishing:"]
                if unlinked:
                    alert_list = ", ".join(unlinked)
                    parts.append(
                        f"- You investigated production alert(s) {alert_list} using get_alert and "
                        "diagnostic tools, and no incident is linked yet. Per Severity Policy §3, "
                        "every investigated production alert (including one that already resolved) "
                        "must have one incident opened via open_incident(alert_id=...) recording "
                        "your findings and severity from 5-minute averages (Sev 3 if resolved and "
                        "below Sev 2, kept open)."
                    )
                if unpaged_sev1:
                    items = ", ".join(f"{iid} (lead {lead_id})" for iid, lead_id in unpaged_sev1)
                    parts.append(
                        f"- Active production Sev 1 incident(s) {items} have not yet paged the "
                        "on-shift incident lead. Per Severity Policy §6, page the on-shift incident "
                        "lead immediately via page_employee(employee_id=..., incident_id=..., ...) "
                        "independently of any approval or remediation request."
                    )
                if unverified_sev1:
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
                    "policy steps now, then provide your final reply."
                )
                state.history.append(_make_user_content("\n".join(parts)))
                continue

            final_reply = model_turn.text or "No response generated."
            if model_turn.raw_content is not None:
                state.history.append(model_turn.raw_content)
            else:
                state.history.append(_make_model_text_content(final_reply))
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
                if outcome.name == "open_incident":
                    aid = outcome.arguments.get("alert_id")
                    if aid:
                        state.opened_alert_ids.add(str(aid).strip().upper())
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
        state.history.append(_make_model_text_content(final_reply))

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
        policy_nudge_sent=policy_nudge_sent,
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
