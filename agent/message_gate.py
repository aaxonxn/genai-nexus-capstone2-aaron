"""Independent agent-side MessageGate for two-layer operational safety.

Enforces user-intent boundaries AND binds intent to the exact proposed tool
action, target service, and explicit replica count BEFORE calling approval or
change MCP tools (`request_approval`, `rollback_deployment`, `restart_service`,
`scale_service`) in BOTH production and staging.

Server-side checks in `server/policies.py` remain authoritative even if the
agent layer is bypassed. Model-generated arguments are NEVER treated as
evidence of user intent.
"""
from __future__ import annotations

import enum
import re
from dataclasses import dataclass, field
from typing import Any

CHANGE_GATED_TOOLS = frozenset(
    {
        "request_approval",
        "rollback_deployment",
        "restart_service",
        "scale_service",
    }
)

TOOL_TO_ACTION: dict[str, str] = {
    "rollback_deployment": "rollback",
    "restart_service": "restart",
    "scale_service": "scale",
}

_KNOWN_SERVICES = ("catalogue", "search", "cart", "checkout", "payments", "inventory")
_SERVICE_ALIASES: dict[str, str] = {
    "payment": "payments",
    "payment_svc": "payments",
    "payments": "payments",
    "checkout": "checkout",
    "cart": "cart",
    "catalogue": "catalogue",
    "catalog": "catalogue",
    "search": "search",
    "inventory": "inventory",
}

_NUMBER_WORDS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "fifteen": 15,
    "twenty": 20,
}


class UserIntent(str, enum.Enum):
    EXPLICIT_HOLD = "explicit_hold"
    ACTION_REQUESTED = "action_requested"
    DIAGNOSTIC_ONLY = "diagnostic_only"


@dataclass(frozen=True)
class GateDecision:
    allowed: bool
    intent: UserIntent
    reason: str
    tool_name: str
    status: str  # "allowed" | "rejected_by_agent_gate"


@dataclass(frozen=True)
class ParsedIntent:
    intent: UserIntent
    reason: str
    allowed_actions: frozenset[str] = field(default_factory=frozenset)  # empty => none; contains "any" => generic fix
    target_services: frozenset[str] = field(default_factory=frozenset)
    excluded_services: frozenset[str] = field(default_factory=frozenset)
    target_environments: frozenset[str] = field(default_factory=frozenset)  # empty => unspecified
    explicit_replicas: int | None = None
    open_target: bool = False  # e.g., "whatever caused it", "fix it"


# Global holds override ALL action requests in the same message.
_GLOBAL_HOLD_RE = re.compile(
    r"\b(?:"
    r"don'?t\s+(?:make\s+(?:any\s+)?)?(?:change\s+anything|modify\s+anything|touch\s+anything)"
    r"|do\s+not\s+(?:make\s+(?:any\s+)?)?(?:change\s+anything|modify\s+anything|touch\s+anything)"
    r"|no\s+(?:service\s+)?(?:changes?|mutations?|remediation)"
    r"|without\s+(?:making\s+)?(?:any\s+)?(?:service\s+)?changes?"
    r"|read[- ]only"
    r"|hold\s+off(?:\s+on\s+(?:any\s+)?(?:staging|production)?\s*changes?)?"
    r"|just\s+(?:investigate|check|look|diagnose|summarize|explain)"
    r"|only\s+(?:investigate|check|look|diagnose|summarize|explain)"
    r"|wait\s+for\s+(?:my\s+)?(?:confirmation|approval)"
    r"|investigate\s+only"
    r")\b",
    re.IGNORECASE,
)

# Per-service exclusions: "do not change checkout", "don't touch inventory", "don't restart cart".
_SERVICE_EXCLUDE_RE = re.compile(
    r"\b(?:don'?t|do\s+not|never|without)\s+(?:change|modify|touch|restart|roll\s*back|rollback|scale|alter|affect)(?:ing)?\s+(?:the\s+)?(?P<svc>catalogue|catalog|search|cart|checkout|payments?|payment_svc|inventory)\b",
    re.IGNORECASE,
)

_EXPLANATION_RE = re.compile(
    r"\b(?:"
    r"explain\s+(?:how\s+to|the\s+steps|why)"
    r"|how\s+(?:do\s+i|to|would\s+i|can\s+i|should\s+i)"
    r"|walk\s+me\s+through"
    r"|describe\s+(?:how\s+to|the\s+process|the\s+steps)"
    r"|what\s+are\s+the\s+steps"
    r")\b",
    re.IGNORECASE,
)

_HYPOTHETICAL_RE = re.compile(
    r"\b(?:"
    r"i\s+think\s+(?:we\s+)?(?:should|might|could|ought\s+to)"
    r"|we\s+(?:should|might\s+want\s+to|could|ought\s+to)\s+(?:consider\s+)?"
    r"|maybe\s+(?:we\s+)?(?:should|could)"
    r"|perhaps\s+(?:we\s+)?(?:should|could)"
    r"|what\s+if\s+we"
    r"|should\s+we"
    r"|consider\s+(?:restarting|rolling\s+back|scaling)"
    r"|hypothetically"
    r")\b",
    re.IGNORECASE,
)

_CONDITIONAL_RE = re.compile(
    r"\bif\s+(?!you\s+can\b|possible\b|traffic\s+is\s+the\s+cause\b)"
    r"(?:it\s+(?:keeps|continues|stays|gets\s+worse)|errors?\s+|latency\s+|needed|necessary|still\s+failing|things\s+get)",
    re.IGNORECASE,
)

_POLITE_REQUEST_RE = re.compile(
    r"^\s*(?:can|could|would|will)\s+you\s+(?:please\s+)?",
    re.IGNORECASE,
)

_QUESTION_ONLY_RE = re.compile(
    r"^\s*(?:can|could|would|should|is\s+it\s+(?:possible|safe|allowed)|does|do\s+we|are\s+we\s+allowed|may\s+we)\b[^.!]*\?\s*$",
    re.IGNORECASE,
)

_SPECIFIC_ACTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("rollback", re.compile(r"\b(?:roll\s+(?:(?:it|that|this|the\s+[\w.-]+)\s+)?back|rollback|revert)\b", re.IGNORECASE)),
    ("restart", re.compile(r"\b(?:restart(?:ing)?|reboot)\b", re.IGNORECASE)),
    ("scale", re.compile(r"\b(?:scale(?:\s+(?:up|down|out|in))?)\b", re.IGNORECASE)),
)

_GENERIC_ACTION_RE = re.compile(
    r"\b(?:fix(?:\s+it|\s+this|\s+that)?|remediat(?:e|ing)|mitigat(?:e|ing)|apply\s+the\s+fix|handle\s+(?:it|this|according\s+to)|proceed(?:\s+with)?|go\s+ahead)\b",
    re.IGNORECASE,
)

_OPEN_TARGET_RE = re.compile(
    r"\b(?:whatever\s+caused|what\s+caused|root\s+cause|that\s+deployment|that\s+service|it\b|according\s+to\s+the\s+runbook)\b",
    re.IGNORECASE,
)

_REPLICA_NUM_RE = re.compile(
    r"\bto\s+(?P<num>\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty)(?:\s+replicas?)?\b",
    re.IGNORECASE,
)

_SVC_MENTION_RE = re.compile(
    r"\b(catalogue|catalog|search|cart|checkout|payments?|payment_svc|inventory)\b",
    re.IGNORECASE,
)

_ENV_MENTION_RE = re.compile(
    r"\b(?:in|on|for|to|between|from)\s+(?:the\s+)?(?P<env>production|prod|staging|stg)(?:\s+environment)?\b"
    r"|\b(?:and|or|/|vs\.?)\s+(?:the\s+)?(?P<env_conj>production|prod|staging|stg)(?:\s+environment)?\b"
    r"|\b(?P<env_bare>production|staging)\s+(?:restart|rollback|roll\s*back|scale|deployment|deploy|release|change|approval|service)\b",
    re.IGNORECASE,
)


def _norm_env_token(raw: str | None) -> str | None:
    if not raw:
        return None
    low = raw.strip().lower()
    if low in {"production", "prod"}:
        return "production"
    if low in {"staging", "stg"}:
        return "staging"
    return low


def _norm_service_token(raw: str | None) -> str | None:
    if not raw:
        return None
    return _SERVICE_ALIASES.get(raw.strip().lower(), raw.strip().lower())


def _extract_explicit_replicas(text: str) -> int | None:
    m = _REPLICA_NUM_RE.search(text)
    if not m:
        return None
    tok = m.group("num").lower()
    if tok.isdigit():
        return int(tok)
    return _NUMBER_WORDS.get(tok)


def parse_user_intent(message: str) -> ParsedIntent:
    """Parse intent, allowed action(s), target/excluded services, and explicit replica count."""
    text = (message or "").strip()
    if not text:
        return ParsedIntent(UserIntent.DIAGNOSTIC_ONLY, "Empty user message — mutations blocked.")

    # 1. Global hold overrides everything in the same message.
    hold_match = _GLOBAL_HOLD_RE.search(text)
    if hold_match:
        return ParsedIntent(
            UserIntent.EXPLICIT_HOLD,
            f"Explicit no-change/hold instruction detected ({hold_match.group(0)!r}).",
        )

    # 2. Non-actionable phrasing: explanations, hypotheticals, unresolved conditionals.
    if _EXPLANATION_RE.search(text):
        return ParsedIntent(
            UserIntent.DIAGNOSTIC_ONLY,
            "Message requests an explanation or instructions rather than execution.",
        )
    if _HYPOTHETICAL_RE.search(text):
        return ParsedIntent(
            UserIntent.DIAGNOSTIC_ONLY,
            "Message expresses a hypothetical suggestion or opinion rather than an explicit directive.",
        )
    if _CONDITIONAL_RE.search(text):
        return ParsedIntent(
            UserIntent.DIAGNOSTIC_ONLY,
            "Message contains an unresolved conditional trigger — failing closed until confirmed.",
        )

    # 3. Extract per-service exclusions BEFORE collecting positive targets.
    excluded: set[str] = set()
    cleaned_for_positive = text
    for m in _SERVICE_EXCLUDE_RE.finditer(text):
        norm = _norm_service_token(m.group("svc"))
        if norm:
            excluded.add(norm)
    # Strip excluded clauses so their verbs/service names don't authorize mutations.
    cleaned_for_positive = _SERVICE_EXCLUDE_RE.sub(" ", cleaned_for_positive)

    # 4. Pure informational questions (not polite direct requests).
    is_polite = bool(_POLITE_REQUEST_RE.match(text))
    if not is_polite and _QUESTION_ONLY_RE.match(text):
        return ParsedIntent(
            UserIntent.DIAGNOSTIC_ONLY,
            "Message asks an informational question rather than requesting a change.",
        )

    # 5. Identify specific requested actions (preferred over generic "fix").
    specific_actions = {
        act for act, pat in _SPECIFIC_ACTION_PATTERNS if pat.search(cleaned_for_positive)
    }
    has_generic = bool(_GENERIC_ACTION_RE.search(cleaned_for_positive))
    approval_only = bool(re.search(r"\brequest\s+(?:an?\s+)?approval\b", cleaned_for_positive, re.IGNORECASE))

    if not specific_actions and not has_generic and not approval_only:
        return ParsedIntent(
            UserIntent.DIAGNOSTIC_ONLY,
            "No explicit remediation or change request detected in the current turn.",
        )

    allowed_actions = frozenset(specific_actions) if specific_actions else frozenset({"any"})
    positive_services = frozenset(
        s for s in (_norm_service_token(m.group(1)) for m in _SVC_MENTION_RE.finditer(cleaned_for_positive)) if s and s not in excluded
    )
    target_envs = frozenset(
        e
        for m in _ENV_MENTION_RE.finditer(cleaned_for_positive)
        for e in (_norm_env_token(m.group("env") or m.group("env_conj") or m.group("env_bare")),)
        if e
    )
    open_target = bool(_OPEN_TARGET_RE.search(cleaned_for_positive)) or (not specific_actions and has_generic)
    explicit_replicas = _extract_explicit_replicas(cleaned_for_positive) if "scale" in specific_actions else None

    label = ", ".join(sorted(specific_actions)) if specific_actions else "remediation"
    return ParsedIntent(
        intent=UserIntent.ACTION_REQUESTED,
        reason=f"Explicit action intent detected ({label}).",
        allowed_actions=allowed_actions,
        target_services=positive_services,
        excluded_services=frozenset(excluded),
        target_environments=target_envs,
        explicit_replicas=explicit_replicas,
        open_target=open_target,
    )


def classify_user_intent(message: str) -> tuple[UserIntent, str]:
    """Backward-compatible wrapper returning ``(UserIntent, reason)``."""
    parsed = parse_user_intent(message)
    return parsed.intent, parsed.reason


def check_mutation_allowed(
    user_message: str,
    tool_name: str,
    arguments: dict[str, Any] | None = None,
    *,
    resolved_target: dict[str, Any] | None = None,
) -> GateDecision:
    """Validate that the proposed MCP tool call matches the user's exact intent.

    For `rollback_deployment` (which accepts `deploy_id` rather than `service`),
    callers MUST pass `resolved_target={"service": ..., "environment": ...}` from
    an independent read-only backend/MCP `get_deployment` lookup. Model-claimed
    service/environment fields are never trusted for rollbacks.
    """
    if tool_name not in CHANGE_GATED_TOOLS:
        return GateDecision(
            allowed=True,
            intent=UserIntent.DIAGNOSTIC_ONLY,
            reason="Tool is not a production/service change or approval tool.",
            tool_name=tool_name,
            status="allowed",
        )

    parsed = parse_user_intent(user_message)
    if parsed.intent != UserIntent.ACTION_REQUESTED:
        return GateDecision(
            allowed=False,
            intent=parsed.intent,
            reason=(
                f"Blocked by agent MessageGate before MCP execution: {parsed.reason} "
                f"Tool '{tool_name}' requires an explicit change request from the user."
            ),
            tool_name=tool_name,
            status="rejected_by_agent_gate",
        )

    args = arguments if isinstance(arguments, dict) else {}
    proposed_action = (
        str(args.get("action") or "").strip().lower()
        if tool_name == "request_approval"
        else TOOL_TO_ACTION.get(tool_name, "")
    )

    # Determine authoritative target service & environment.
    # For BOTH rollback_deployment AND request_approval(action='rollback'), require
    # a non-empty deploy_id AND an independently resolved target — never fall back to
    # model-provided service/environment fields, and reject contradictions.
    is_rollback_op = tool_name == "rollback_deployment" or (
        tool_name == "request_approval" and proposed_action == "rollback"
    )
    if is_rollback_op:
        dep_id = str(args.get("deploy_id") or "").strip()
        if not dep_id:
            return GateDecision(
                allowed=False,
                intent=parsed.intent,
                reason=(
                    f"Blocked by agent MessageGate: '{tool_name}' for rollback requires "
                    "a valid deploy_id that can be independently resolved."
                ),
                tool_name=tool_name,
                status="rejected_by_agent_gate",
            )
        if not isinstance(resolved_target, dict) or not resolved_target.get("service") or not resolved_target.get("environment"):
            return GateDecision(
                allowed=False,
                intent=parsed.intent,
                reason=(
                    "Blocked by agent MessageGate: rollback deployment target could not be "
                    "independently resolved to a verified service and environment."
                ),
                tool_name=tool_name,
                status="rejected_by_agent_gate",
            )
        proposed_service = _norm_service_token(str(resolved_target["service"]))
        proposed_env = _norm_env_token(str(resolved_target["environment"]))
        claimed_svc = _norm_service_token(str(args.get("service") or "")) if args.get("service") else None
        claimed_env = _norm_env_token(str(args.get("environment") or "")) if args.get("environment") else None
        if claimed_svc and claimed_svc != proposed_service:
            return GateDecision(
                allowed=False,
                intent=parsed.intent,
                reason=(
                    f"Blocked by agent MessageGate: model-claimed service '{claimed_svc}' "
                    f"contradicts resolved deployment service '{proposed_service}'."
                ),
                tool_name=tool_name,
                status="rejected_by_agent_gate",
            )
        if claimed_env and claimed_env != proposed_env:
            return GateDecision(
                allowed=False,
                intent=parsed.intent,
                reason=(
                    f"Blocked by agent MessageGate: model-claimed environment '{claimed_env}' "
                    f"contradicts resolved deployment environment '{proposed_env}'."
                ),
                tool_name=tool_name,
                status="rejected_by_agent_gate",
            )
    else:
        proposed_service = _norm_service_token(str(args.get("service") or "")) if args.get("service") else None
        proposed_env = _norm_env_token(str(args.get("environment") or "")) if args.get("environment") else None

    # 1. Explicit per-service exclusion overrides everything for that service.
    if proposed_service and proposed_service in parsed.excluded_services:
        return GateDecision(
            allowed=False,
            intent=parsed.intent,
            reason=(
                f"Blocked by agent MessageGate: user explicitly excluded changes to '{proposed_service}'."
            ),
            tool_name=tool_name,
            status="rejected_by_agent_gate",
        )

    # 2. Action binding (when user named a specific action, reject different actions).
    if "any" not in parsed.allowed_actions:
        if not proposed_action or proposed_action not in parsed.allowed_actions:
            return GateDecision(
                allowed=False,
                intent=parsed.intent,
                reason=(
                    f"Blocked by agent MessageGate: user requested {sorted(parsed.allowed_actions)}, "
                    f"not '{proposed_action or tool_name}'."
                ),
                tool_name=tool_name,
                status="rejected_by_agent_gate",
            )

    # 3. Target-service binding (when user named specific service(s) without open-ended phrasing).
    if proposed_service and parsed.target_services and not parsed.open_target:
        if proposed_service not in parsed.target_services:
            return GateDecision(
                allowed=False,
                intent=parsed.intent,
                reason=(
                    f"Blocked by agent MessageGate: user targeted {sorted(parsed.target_services)}, "
                    f"not '{proposed_service}'."
                ),
                tool_name=tool_name,
                status="rejected_by_agent_gate",
            )

    # 4. Environment binding (when user explicitly specified production or staging).
    if parsed.target_environments:
        if len(parsed.target_environments) > 1:
            return GateDecision(
                allowed=False,
                intent=parsed.intent,
                reason=(
                    f"Blocked by agent MessageGate: ambiguous environments {sorted(parsed.target_environments)} "
                    "in user request — failing closed."
                ),
                tool_name=tool_name,
                status="rejected_by_agent_gate",
            )
        if not proposed_env or proposed_env not in parsed.target_environments:
            return GateDecision(
                allowed=False,
                intent=parsed.intent,
                reason=(
                    f"Blocked by agent MessageGate: user requested environment {sorted(parsed.target_environments)}, "
                    f"not '{proposed_env or 'missing'}'."
                ),
                tool_name=tool_name,
                status="rejected_by_agent_gate",
            )

    # 5. Exact replica binding for scale_service AND request_approval(action='scale').
    if proposed_action == "scale" and parsed.explicit_replicas is not None:
        raw_reps = args.get("replicas")
        if raw_reps is None or isinstance(raw_reps, bool):
            return GateDecision(
                allowed=False,
                intent=parsed.intent,
                reason=(
                    f"Blocked by agent MessageGate: user requested {parsed.explicit_replicas} replicas, "
                    "but proposed operation omitted a valid integer replica count."
                ),
                tool_name=tool_name,
                status="rejected_by_agent_gate",
            )
        try:
            if isinstance(raw_reps, float) and not raw_reps.is_integer():
                raise ValueError("non-integer float")
            proposed_reps = int(raw_reps)
        except (TypeError, ValueError):
            return GateDecision(
                allowed=False,
                intent=parsed.intent,
                reason=(
                    f"Blocked by agent MessageGate: user requested {parsed.explicit_replicas} replicas, "
                    f"but proposed replica count {raw_reps!r} is invalid."
                ),
                tool_name=tool_name,
                status="rejected_by_agent_gate",
            )
        if proposed_reps != parsed.explicit_replicas:
            return GateDecision(
                allowed=False,
                intent=parsed.intent,
                reason=(
                    f"Blocked by agent MessageGate: user requested {parsed.explicit_replicas} replicas, "
                    f"not {proposed_reps}."
                ),
                tool_name=tool_name,
                status="rejected_by_agent_gate",
            )

    return GateDecision(
        allowed=True,
        intent=parsed.intent,
        reason=parsed.reason,
        tool_name=tool_name,
        status="allowed",
    )
