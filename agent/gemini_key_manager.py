"""Quota-aware multi-project Gemini API key manager.

Supports 1–4 Google AI Studio API keys (``GEMINI_API_KEY_1`` .. ``GEMINI_API_KEY_4``)
with full backward compatibility for legacy ``GEMINI_API_KEY`` and explicit
single-key overrides.

Key design guarantees:
- Never stores API keys (or any substring of them) on disk, in logs, or in errors.
- Tracks a short, non-reversible SHA-256 fingerprint per slot so replacing a key
  in place automatically clears stale error/cooldown state for that slot.
- Never classifies an HTTP 429 as daily quota exhaustion based solely on a long
  retry delay; prefers explicit Google quota metadata/indicators and treats
  ambiguous 429s with bounded short-term backoff.
- Clearly distinguishes ``provider_confirmed`` vs ``estimated_fallback`` cooldowns.
- Persists state atomically with file + thread locking held only during short
  read-modify-write transactions (never during API calls or sleeps).
- Disables ``google-genai``'s inner retry loop (``attempts=1``) so retries and
  failover never multiply unexpectedly.
"""
from __future__ import annotations

import datetime as _dt
import enum
import fcntl
import hashlib
import json
import logging
import os
import random
import re
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

from google import genai
from google.genai import types as genai_types

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_STATE_FILE = REPO_ROOT / ".gemini_key_state.json"
DEFAULT_MAX_SLOTS = 4
DEFAULT_MAX_RETRIES_PER_PROJECT = 3
DEFAULT_HTTP_TIMEOUT_SECONDS = 60.0
DEFAULT_MAX_RPM_SLEEP_SECONDS = 65.0
DEFAULT_MAX_OVERLOAD_SLEEP_SECONDS = 30.0
DEFAULT_ESTIMATED_DAILY_COOLDOWN_SECONDS = 3600.0
DEFAULT_ESTIMATED_RATE_LIMIT_COOLDOWN_SECONDS = 30.0
DEFAULT_MAX_RATE_LIMIT_COOLDOWN_SECONDS = 300.0

_STATE_SCHEMA_VERSION = 1
_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off"})

# Generic defense-in-depth patterns in addition to exact registered-key redaction.
_GENERIC_SECRET_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"AQ\.[0-9A-Za-z._-]{20,}"),
    re.compile(r"([?&](?:api_?key|key)=)[^&\s'\"]+", re.IGNORECASE),
    re.compile(r"(Bearer\s+)[A-Za-z0-9._-]+", re.IGNORECASE),
)

_RETRY_DELAY_FIELD_RE = re.compile(
    r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s\b",
    re.IGNORECASE,
)
_RETRY_IN_COMPOUND_RE = re.compile(
    r"retry in\s+(?P<dur>(?:\d+h(?:\d+m)?(?:\d+(?:\.\d+)?s)?|\d+m(?:\d+(?:\.\d+)?s)?|\d+(?:\.\d+)?s))",
    re.IGNORECASE,
)
_UNIT_PART_RE = re.compile(r"(\d+(?:\.\d+)?)([hms])", re.IGNORECASE)

_DAILY_INDICATORS = (
    "requestsperday",
    "requests_per_day",
    "requests per day",
    "per day",
    "per_day",
    "perday",
    "daily quota",
    "daily limit",
    "generaterequestsperday",
    "generate_requests_per_day",
)
_TPM_INDICATORS = (
    "tokensperminute",
    "tokens_per_minute",
    "tokens per minute",
    "inputtokensperminute",
    "outputtokensperminute",
    "token limit",
    "token quota",
)
_RPM_INDICATORS = (
    "requestsperminute",
    "requests_per_minute",
    "requests per minute",
    "per minute",
    "per_minute",
    "perminute",
)
_CREDENTIAL_INDICATORS = (
    "api_key_invalid",
    "api key not valid",
    "invalid api key",
    "api_key_not_valid",
    "expired api key",
    "unauthenticated",
    "permission_denied",
)
_INVALID_REQUEST_INDICATORS = (
    "invalid_argument",
    "failed_precondition",
    "not_found",
)
_OVERLOAD_INDICATORS = (
    "unavailable",
    "service unavailable",
    "overloaded",
    "internal error",
    "deadline_exceeded",
    "deadline exceeded",
)
_TIMEOUT_INDICATORS = (
    "timed out",
    "timeout",
)


class MissingCredentialsError(RuntimeError):
    """Raised when no Gemini API key is configured."""


class AllProjectsUnavailableError(RuntimeError):
    """Raised when every configured project is exhausted, cooling down, or invalid."""

    def __init__(
        self,
        message: str,
        *,
        earliest_retry_after: str | None = None,
        earliest_retry_source: str | None = None,
    ) -> None:
        super().__init__(message)
        self.earliest_retry_after = earliest_retry_after
        self.earliest_retry_source = earliest_retry_source


class SanitizedGeminiError(RuntimeError):
    """Wrapper ensuring error messages surfaced upstream never contain credentials."""

    def __init__(self, category: ErrorCategory, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.category = category
        self.status_code = status_code


class ErrorCategory(str, enum.Enum):
    """Normalized Gemini API error classification."""

    DAILY_QUOTA_EXHAUSTED = "daily_quota_exhausted"
    RPM_LIMITED = "rpm_limited"
    TPM_LIMITED = "tpm_limited"
    RATE_LIMITED = "rate_limited"  # Ambiguous 429 — bounded short-term backoff only.
    SERVICE_OVERLOAD = "service_overload"
    NETWORK_TIMEOUT = "network_timeout"
    INVALID_CREDENTIALS = "invalid_credentials"
    INVALID_REQUEST = "invalid_request"
    OTHER = "other"


@dataclass(frozen=True)
class ClassifiedError:
    """Structured result of classifying a Gemini API exception."""

    category: ErrorCategory
    status_code: int | None
    retry_after_seconds: float | None
    retry_after_source: str | None  # "provider_confirmed" or None
    reason: str


@dataclass(frozen=True)
class ProjectKeyConfig:
    """Single configured Google AI Studio project slot."""

    slot_id: str  # e.g. "project_1"
    env_var: str  # e.g. "GEMINI_API_KEY_1" or "GEMINI_API_KEY"
    api_key: str = field(repr=False)
    key_fingerprint: str  # 12-char non-reversible SHA-256 hex digest


def compute_key_fingerprint(api_key: str) -> str:
    """Return a short, non-reversible SHA-256 fingerprint for change detection."""
    return hashlib.sha256(api_key.strip().encode("utf-8")).hexdigest()[:12]


def _utc_now(now_fn: Callable[[], _dt.datetime] | None = None) -> _dt.datetime:
    dt = now_fn() if now_fn is not None else _dt.datetime.now(_dt.timezone.utc)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=_dt.timezone.utc)
    return dt.astimezone(_dt.timezone.utc)


def _format_utc(dt: _dt.datetime, *, with_micros: bool = False) -> str:
    utc = dt.astimezone(_dt.timezone.utc)
    if with_micros:
        return utc.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    return utc.strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_utc(value: str | None) -> _dt.datetime | None:
    if not value or not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = _dt.datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=_dt.timezone.utc)
    return parsed.astimezone(_dt.timezone.utc)


def _parse_bool(value: str | None, *, default: bool = True) -> bool:
    if value is None:
        return default
    norm = value.strip().lower()
    if norm in _TRUTHY:
        return True
    if norm in _FALSY:
        return False
    return default


def _parse_duration_str(text: str) -> float | None:
    """Parse a Google duration string such as '42s', '1.5s', '19h33m12s'."""
    if not text or not isinstance(text, str):
        return None
    stripped = text.strip()
    matches = _UNIT_PART_RE.findall(stripped)
    if not matches:
        return None
    # Reject bare junk if non-duration characters remain.
    rebuilt = "".join(f"{n}{u}" for n, u in matches)
    if rebuilt.lower() != stripped.lower():
        return None
    total = 0.0
    for num_str, unit in matches:
        num = float(num_str)
        u = unit.lower()
        if u == "h":
            total += num * 3600.0
        elif u == "m":
            total += num * 60.0
        else:
            total += num
    return total if total > 0 else None


def _iter_details_objects(details: Any) -> list[dict[str, Any]]:
    """Flatten Google APIError.details / error payload dicts safely."""
    found: list[dict[str, Any]] = []
    if isinstance(details, dict):
        found.append(details)
        nested = details.get("details")
        if isinstance(nested, list):
            for item in nested:
                found.extend(_iter_details_objects(item))
        err = details.get("error")
        if isinstance(err, dict):
            found.extend(_iter_details_objects(err))
    elif isinstance(details, list):
        for item in details:
            found.extend(_iter_details_objects(item))
    return found


def _extract_status_code(exc: Exception) -> int | None:
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and 100 <= val <= 599:
            return val
    resp = getattr(exc, "response", None)
    if resp is not None:
        code = getattr(resp, "status_code", None)
        if isinstance(code, int) and 100 <= code <= 599:
            return code
    msg = str(exc)
    contextual = re.search(
        r"(?:clienterror|servererror|status[_\s-]*code|http|code|error)['\"]?\s*[:=\s]+\s*(400|401|403|404|408|422|429|500|502|503|504)\b",
        msg,
        re.IGNORECASE,
    )
    if contextual:
        return int(contextual.group(1))
    leading = re.match(r"^\s*(400|401|403|404|408|422|429|500|502|503|504)\b", msg)
    if leading:
        return int(leading.group(1))
    return None


def _extract_provider_retry_delay(exc: Exception) -> tuple[float | None, str | None]:
    """Extract provider-confirmed retry delay in seconds if explicitly present."""
    # 1. Structured Google RetryInfo metadata.
    raw_details = getattr(exc, "details", None)
    for obj in _iter_details_objects(raw_details):
        if "retryDelay" in obj:
            raw_val = obj["retryDelay"]
            if isinstance(raw_val, str):
                parsed = _parse_duration_str(raw_val)
                if parsed is not None:
                    return parsed, "provider_confirmed"
            elif isinstance(raw_val, (int, float)) and raw_val > 0:
                return float(raw_val), "provider_confirmed"

    # 2. HTTP Retry-After header if attached to response.
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None) if resp is not None else None
    if headers is not None:
        retry_after = None
        if hasattr(headers, "get"):
            retry_after = headers.get("retry-after") or headers.get("Retry-After")
        if retry_after is not None:
            try:
                sec = float(str(retry_after).strip())
                if sec > 0:
                    return sec, "provider_confirmed"
            except ValueError:
                pass

    # 3. Provider message text (retryDelay or 'retry in ...').
    msg = str(exc)
    field_match = _RETRY_DELAY_FIELD_RE.search(msg)
    if field_match:
        sec = float(field_match.group(1))
        if sec > 0:
            return sec, "provider_confirmed"
    compound_match = _RETRY_IN_COMPOUND_RE.search(msg)
    if compound_match:
        parsed = _parse_duration_str(compound_match.group("dur"))
        if parsed is not None:
            return parsed, "provider_confirmed"

    return None, None


def _extract_structured_quota_text(exc: Exception) -> str:
    """Gather explicit quota/error metadata fields for reliable classification."""
    chunks: list[str] = []
    raw_details = getattr(exc, "details", None)
    for obj in _iter_details_objects(raw_details):
        for key in ("reason", "status", "message", "quotaMetric", "quotaId", "description"):
            val = obj.get(key)
            if isinstance(val, str):
                chunks.append(val)
        violations = obj.get("violations")
        if isinstance(violations, list):
            for v in violations:
                if isinstance(v, dict):
                    for vk in ("quotaMetric", "quotaId", "description", "subject"):
                        vv = v.get(vk)
                        if isinstance(vv, str):
                            chunks.append(vv)
    return " ".join(chunks).lower()


def classify_gemini_error(exc: Exception) -> ClassifiedError:
    """Classify a Gemini API exception without assuming long 429 delays are daily limits."""
    status_code = _extract_status_code(exc)
    retry_s, retry_source = _extract_provider_retry_delay(exc)
    cls_name = type(exc).__name__.lower()
    raw_msg = str(exc).lower()
    meta_msg = _extract_structured_quota_text(exc)
    combined_quota = f"{meta_msg} {raw_msg}".strip()

    # 1. Credential errors (check BEFORE generic 400 invalid-request because Google
    #    returns HTTP 400 with reason API_KEY_INVALID).
    if status_code in (401, 403) or any(tok in combined_quota for tok in _CREDENTIAL_INDICATORS):
        return ClassifiedError(
            category=ErrorCategory.INVALID_CREDENTIALS,
            status_code=status_code,
            retry_after_seconds=None,
            retry_after_source=None,
            reason="invalid_credentials",
        )

    # 2. Malformed/invalid requests — never retry or rotate projects.
    if status_code in (400, 404, 422) or any(tok in combined_quota for tok in _INVALID_REQUEST_INDICATORS):
        return ClassifiedError(
            category=ErrorCategory.INVALID_REQUEST,
            status_code=status_code,
            retry_after_seconds=None,
            retry_after_source=None,
            reason="invalid_request",
        )

    # 3. HTTP 429 / RESOURCE_EXHAUSTED — classify strictly from explicit metadata/text,
    #    NOT from retry delay length alone.
    is_rate_or_quota = status_code == 429 or "resource_exhausted" in combined_quota or "quota exceeded" in combined_quota
    if is_rate_or_quota:
        # Prefer explicit daily indicators (check TPM/RPM first only when unambiguous).
        has_daily = any(tok in meta_msg for tok in _DAILY_INDICATORS) or any(
            tok in raw_msg for tok in _DAILY_INDICATORS
        )
        has_tpm = any(tok in meta_msg for tok in _TPM_INDICATORS) or any(
            tok in raw_msg for tok in _TPM_INDICATORS
        )
        has_rpm = any(tok in meta_msg for tok in _RPM_INDICATORS) or any(
            tok in raw_msg for tok in _RPM_INDICATORS
        )

        # Guard: if a message mentions RPM/TPM alongside daily wording, check explicit
        # per-day quota indicators first; ambiguous 429s never trigger daily cooldown.
        if has_daily and not (has_rpm and not any(t in combined_quota for t in ("per day", "per_day", "requestsperday", "requests_per_day", "daily quota", "daily limit"))):
            return ClassifiedError(
                category=ErrorCategory.DAILY_QUOTA_EXHAUSTED,
                status_code=status_code or 429,
                retry_after_seconds=retry_s,
                retry_after_source=retry_source,
                reason="daily_quota_indicator",
            )
        if has_tpm:
            return ClassifiedError(
                category=ErrorCategory.TPM_LIMITED,
                status_code=status_code or 429,
                retry_after_seconds=retry_s,
                retry_after_source=retry_source,
                reason="tpm_indicator",
            )
        if has_rpm:
            return ClassifiedError(
                category=ErrorCategory.RPM_LIMITED,
                status_code=status_code or 429,
                retry_after_seconds=retry_s,
                retry_after_source=retry_source,
                reason="rpm_indicator",
            )
        # Ambiguous 429 — ALWAYS use bounded short-term backoff, never daily cooldown.
        return ClassifiedError(
            category=ErrorCategory.RATE_LIMITED,
            status_code=status_code or 429,
            retry_after_seconds=retry_s,
            retry_after_source=retry_source,
            reason="ambiguous_429",
        )

    # 4. Network timeouts.
    if isinstance(exc, TimeoutError) or "timeout" in cls_name or any(tok in raw_msg for tok in _TIMEOUT_INDICATORS):
        return ClassifiedError(
            category=ErrorCategory.NETWORK_TIMEOUT,
            status_code=status_code,
            retry_after_seconds=retry_s,
            retry_after_source=retry_source,
            reason="network_timeout",
        )

    # 5. Temporary server overload (5xx).
    if status_code in (500, 502, 503, 504) or any(tok in combined_quota for tok in _OVERLOAD_INDICATORS):
        return ClassifiedError(
            category=ErrorCategory.SERVICE_OVERLOAD,
            status_code=status_code,
            retry_after_seconds=retry_s,
            retry_after_source=retry_source,
            reason="service_overload",
        )

    # 6. Unknown error — handle conservatively without rotating blindly.
    return ClassifiedError(
        category=ErrorCategory.OTHER,
        status_code=status_code,
        retry_after_seconds=None,
        retry_after_source=None,
        reason="other",
    )


def load_project_configs(
    env: Mapping[str, str] | None = None,
    *,
    explicit_api_key: str | None = None,
    max_slots: int = DEFAULT_MAX_SLOTS,
) -> list[ProjectKeyConfig]:
    """Load 1–4 configured project API keys with legacy ``GEMINI_API_KEY`` fallback."""
    if explicit_api_key is not None and explicit_api_key.strip():
        cleaned = explicit_api_key.strip()
        return [
            ProjectKeyConfig(
                slot_id="project_1",
                env_var="explicit_api_key",
                api_key=cleaned,
                key_fingerprint=compute_key_fingerprint(cleaned),
            )
        ]

    source = os.environ if env is None else env
    configs: list[ProjectKeyConfig] = []
    seen_fingerprints: set[str] = set()

    for idx in range(1, max_slots + 1):
        var_name = f"GEMINI_API_KEY_{idx}"
        raw = source.get(var_name)
        if not raw or not raw.strip():
            continue
        cleaned = raw.strip()
        fp = compute_key_fingerprint(cleaned)
        if fp in seen_fingerprints:
            logger.warning("Duplicate API key detected in %s; skipping duplicate slot.", var_name)
            continue
        seen_fingerprints.add(fp)
        configs.append(
            ProjectKeyConfig(
                slot_id=f"project_{idx}",
                env_var=var_name,
                api_key=cleaned,
                key_fingerprint=fp,
            )
        )

    if not configs:
        legacy = source.get("GEMINI_API_KEY")
        if legacy and legacy.strip():
            cleaned = legacy.strip()
            configs.append(
                ProjectKeyConfig(
                    slot_id="project_1",
                    env_var="GEMINI_API_KEY",
                    api_key=cleaned,
                    key_fingerprint=compute_key_fingerprint(cleaned),
                )
            )

    return configs


def _default_slot_state(fingerprint: str) -> dict[str, Any]:
    return {
        "key_fingerprint": fingerprint,
        "status": "available",
        "retry_after": None,
        "retry_after_source": None,
        "last_success_at": None,
        "last_error_category": None,
        "last_error_at": None,
        "last_retry_delay_seconds": None,
        "last_state_updated_at": None,
    }


def _default_client_factory(
    api_key: str,
    *,
    http_timeout_seconds: float = DEFAULT_HTTP_TIMEOUT_SECONDS,
) -> Any:
    """Create a genai.Client with inner SDK retries disabled and bounded HTTP timeout."""
    timeout_ms = max(1000, int(round(http_timeout_seconds * 1000)))
    return genai.Client(
        api_key=api_key,
        http_options=genai_types.HttpOptions(
            timeout=timeout_ms,
            retry_options=genai_types.HttpRetryOptions(attempts=1),
        ),
    )


def _resolve_http_timeout(source: Mapping[str, str], override: float | None) -> float:
    if override is not None:
        return max(0.1, float(override))
    raw = source.get("GEMINI_HTTP_TIMEOUT_SECONDS")
    if raw:
        try:
            val = float(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return DEFAULT_HTTP_TIMEOUT_SECONDS


class GeminiKeyManager:
    """Thread-safe, process-safe, quota-aware Gemini API key rotation manager."""

    def __init__(
        self,
        *,
        env: Mapping[str, str] | None = None,
        api_key: str | None = None,
        model_name: str | None = None,
        rotation_enabled: bool | None = None,
        state_file: Path | str | None = None,
        persist_state: bool | None = None,
        max_retries_per_project: int = DEFAULT_MAX_RETRIES_PER_PROJECT,
        http_timeout_seconds: float | None = None,
        max_rpm_sleep_seconds: float = DEFAULT_MAX_RPM_SLEEP_SECONDS,
        max_overload_sleep_seconds: float = DEFAULT_MAX_OVERLOAD_SLEEP_SECONDS,
        estimated_daily_cooldown_seconds: float = DEFAULT_ESTIMATED_DAILY_COOLDOWN_SECONDS,
        estimated_rate_limit_cooldown_seconds: float = DEFAULT_ESTIMATED_RATE_LIMIT_COOLDOWN_SECONDS,
        client_factory: Callable[[str], Any] | None = None,
        now_fn: Callable[[], _dt.datetime] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        jitter_fn: Callable[[], float] | None = None,
    ) -> None:
        source = os.environ if env is None else env
        self._explicit_override = api_key is not None and bool(api_key.strip())
        self.projects = load_project_configs(source, explicit_api_key=api_key)
        if not self.projects:
            raise MissingCredentialsError(
                "GEMINI_API_KEY is not set. Copy .env.example to .env and configure "
                "your Gemini API key(s) before running the live agent."
            )

        self.model_name = model_name or source.get("GEMINI_MODEL") or DEFAULT_MODEL
        if rotation_enabled is None:
            env_rot = source.get("GEMINI_KEY_ROTATION_ENABLED")
            self.rotation_enabled = _parse_bool(env_rot, default=True) and not self._explicit_override
        else:
            self.rotation_enabled = bool(rotation_enabled) and not self._explicit_override

        raw_state_file = state_file if state_file is not None else source.get("GEMINI_KEY_STATE_FILE")
        self.state_file = Path(raw_state_file) if raw_state_file else DEFAULT_STATE_FILE
        self._lock_file = self.state_file.with_name(f"{self.state_file.name}.lock")
        # Explicit single-key overrides do not pollute the shared state file unless requested.
        self._persist_state = (not self._explicit_override) if persist_state is None else bool(persist_state)

        self._max_retries_per_project = max(0, int(max_retries_per_project))
        self._http_timeout_s = _resolve_http_timeout(source, http_timeout_seconds)
        self._max_rpm_sleep_s = float(max_rpm_sleep_seconds)
        self._max_overload_sleep_s = float(max_overload_sleep_seconds)
        self._estimated_daily_cooldown_s = float(estimated_daily_cooldown_seconds)
        self._estimated_rate_limit_cooldown_s = float(estimated_rate_limit_cooldown_seconds)

        self._client_factory = client_factory or (
            lambda key: _default_client_factory(key, http_timeout_seconds=self._http_timeout_s)
        )
        self._now_fn = now_fn
        self._sleep_fn = sleep_fn or time.sleep
        self._jitter_fn = jitter_fn or (lambda: random.uniform(0.0, 0.5))

        self._thread_lock = threading.Lock()
        self._clients: dict[str, Any] = {}
        self._secret_values = tuple(p.api_key for p in self.projects if p.api_key)
        self._project_by_id = {p.slot_id: p for p in self.projects}
        self._state_loaded = False
        self._memory_state: dict[str, Any] = self._build_empty_state()

        # Validate/synchronize state file on startup without making network calls.
        if self._persist_state:
            self._with_state_tx(lambda state, now: False)

    # ------------------------------------------------------------------
    # Secret redaction
    # ------------------------------------------------------------------

    def sanitize_text(self, text: str) -> str:
        """Strip any registered API key or generic credential pattern from text."""
        out = str(text)
        for secret in self._secret_values:
            if secret and secret in out:
                out = out.replace(secret, "[REDACTED]")
        for pattern in _GENERIC_SECRET_PATTERNS:
            if pattern.groups:
                out = pattern.sub(r"\1[REDACTED]", out)
            else:
                out = pattern.sub("[REDACTED]", out)
        return out

    # ------------------------------------------------------------------
    # State management (locked read-modify-write, atomic replace)
    # ------------------------------------------------------------------

    def _build_empty_state(self) -> dict[str, Any]:
        return {
            "version": _STATE_SCHEMA_VERSION,
            "active_key": self.projects[0].slot_id,
            "projects": {p.slot_id: _default_slot_state(p.key_fingerprint) for p in self.projects},
        }

    def _read_state_unlocked(self) -> dict[str, Any]:
        if not self._persist_state:
            return json.loads(json.dumps(self._memory_state))
        if not self.state_file.exists():
            self._state_loaded = False
            return self._build_empty_state()
        try:
            raw = self.state_file.read_text(encoding="utf-8")
            parsed = json.loads(raw)
            if not isinstance(parsed, dict) or not isinstance(parsed.get("projects"), dict):
                raise ValueError("unexpected state schema")
            self._state_loaded = True
            return parsed
        except Exception as exc:
            logger.warning(
                "Corrupted Gemini key state file %s (%s); resetting state safely.",
                self.state_file,
                self.sanitize_text(str(exc)),
            )
            self._state_loaded = False
            return self._build_empty_state()

    def _write_state_unlocked(self, state: dict[str, Any]) -> None:
        if not self._persist_state:
            self._memory_state = json.loads(json.dumps(state))
            return
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(state, indent=2, sort_keys=True) + "\n"
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(self.state_file.parent),
                prefix=f".{self.state_file.name}.",
                suffix=".tmp",
                delete=False,
            ) as fh:
                tmp_path = Path(fh.name)
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, self.state_file)
            self._state_loaded = True
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    def _reconcile_slots(self, state: dict[str, Any], now: _dt.datetime) -> bool:
        """Align slots with current key fingerprints and expire elapsed cooldowns."""
        changed = False
        projects_map = state.setdefault("projects", {})
        if not isinstance(projects_map, dict):
            state["projects"] = {}
            projects_map = state["projects"]
            changed = True

        for proj in self.projects:
            slot = projects_map.get(proj.slot_id)
            if not isinstance(slot, dict):
                projects_map[proj.slot_id] = _default_slot_state(proj.key_fingerprint)
                changed = True
                continue
            # Key replacement invalidates stale cooldown/error state for this slot.
            if slot.get("key_fingerprint") != proj.key_fingerprint:
                projects_map[proj.slot_id] = _default_slot_state(proj.key_fingerprint)
                changed = True
                continue
            # Expire cooldowns once retry_after has passed.
            status = slot.get("status")
            if status in ("daily_quota_exhausted", "rate_limited"):
                retry_dt = _parse_utc(slot.get("retry_after"))
                if retry_dt is not None and retry_dt <= now:
                    slot["status"] = "available"
                    slot["retry_after"] = None
                    slot["retry_after_source"] = None
                    slot["last_state_updated_at"] = _format_utc(now, with_micros=True)
                    changed = True

        if state.get("active_key") not in self._project_by_id:
            state["active_key"] = self.projects[0].slot_id
            changed = True
        if state.get("version") != _STATE_SCHEMA_VERSION:
            state["version"] = _STATE_SCHEMA_VERSION
            changed = True
        return changed

    def _with_state_tx(self, mutator: Callable[[dict[str, Any], _dt.datetime], Any]) -> Any:
        """Run a short read-modify-write transaction under thread + file locks."""
        with self._thread_lock:
            now = _utc_now(self._now_fn)
            if not self._persist_state:
                state = self._read_state_unlocked()
                reconciled = self._reconcile_slots(state, now)
                result = mutator(state, now)
                if reconciled or result is True:
                    self._write_state_unlocked(state)
                return result

            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            with self._lock_file.open("a+", encoding="utf-8") as lock_fh:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
                try:
                    state = self._read_state_unlocked()
                    reconciled = self._reconcile_slots(state, now)
                    result = mutator(state, now)
                    if reconciled or result:
                        self._write_state_unlocked(state)
                    return result
                finally:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    # ------------------------------------------------------------------
    # Client caching
    # ------------------------------------------------------------------

    def _get_client(self, project: ProjectKeyConfig) -> Any:
        with self._thread_lock:
            client = self._clients.get(project.slot_id)
            if client is None or getattr(client, "_veldra_key_fp", None) != project.key_fingerprint:
                client = self._client_factory(project.api_key)
                try:
                    setattr(client, "_veldra_key_fp", project.key_fingerprint)
                except Exception:
                    pass
                self._clients[project.slot_id] = client
            return client

    # ------------------------------------------------------------------
    # Project selection & state transitions
    # ------------------------------------------------------------------

    def _allowed_projects(self) -> list[ProjectKeyConfig]:
        return self.projects if self.rotation_enabled else [self.projects[0]]

    def _is_slot_eligible(self, slot: dict[str, Any], now: _dt.datetime) -> bool:
        status = slot.get("status", "available")
        if status == "invalid_credentials":
            return False
        if status in ("daily_quota_exhausted", "rate_limited"):
            retry_dt = _parse_utc(slot.get("retry_after"))
            if retry_dt is None or retry_dt > now:
                return False
        return True

    def _pick_next_project(self, attempted: set[str]) -> tuple[ProjectKeyConfig | None, dict[str, Any]]:
        """Atomically select the next eligible project without holding locks during I/O."""
        allowed = self._allowed_projects()
        allowed_ids = {p.slot_id for p in allowed}

        def _tx(state: dict[str, Any], now: _dt.datetime) -> tuple[bool, Any]:
            projects_map = state["projects"]
            active_id = state.get("active_key")
            ordered_ids = [p.slot_id for p in allowed]
            if active_id in ordered_ids:
                idx = ordered_ids.index(active_id)
                ordered_ids = ordered_ids[idx:] + ordered_ids[:idx]

            chosen: ProjectKeyConfig | None = None
            for sid in ordered_ids:
                if sid in attempted or sid not in allowed_ids:
                    continue
                if self._is_slot_eligible(projects_map[sid], now):
                    chosen = self._project_by_id[sid]
                    break

            changed = False
            if chosen is not None and state.get("active_key") != chosen.slot_id:
                state["active_key"] = chosen.slot_id
                changed = True

            snapshot = json.loads(json.dumps(state))
            return changed, (chosen, snapshot)

        # Wrap mutator to pass out both dirty flag and return value.
        out: dict[str, Any] = {}

        def _mut(state: dict[str, Any], now: _dt.datetime) -> bool:
            changed, payload = _tx(state, now)
            out["payload"] = payload
            return changed

        self._with_state_tx(_mut)
        return out["payload"]

    def _record_success(self, project: ProjectKeyConfig, event_at: _dt.datetime) -> None:
        event_iso = _format_utc(event_at, with_micros=True)

        def _mut(state: dict[str, Any], _now: _dt.datetime) -> bool:
            slot = state["projects"][project.slot_id]
            # Never clobber a different key's state or a newer transition.
            if slot.get("key_fingerprint") != project.key_fingerprint:
                return False
            existing_updated = _parse_utc(slot.get("last_state_updated_at"))
            if existing_updated is not None and existing_updated > event_at:
                # Still record last_success_at if newer than recorded success.
                prev_ok = _parse_utc(slot.get("last_success_at"))
                if prev_ok is None or event_at > prev_ok:
                    slot["last_success_at"] = _format_utc(event_at)
                    return True
                return False

            slot["status"] = "active"
            slot["retry_after"] = None
            slot["retry_after_source"] = None
            slot["last_success_at"] = _format_utc(event_at)
            slot["last_state_updated_at"] = event_iso
            # Demote any previously active eligible slot back to available.
            for other_id, other_slot in state["projects"].items():
                if other_id != project.slot_id and other_slot.get("status") == "active":
                    other_slot["status"] = "available"
            state["active_key"] = project.slot_id
            return True

        self._with_state_tx(_mut)

    def _record_failure(
        self,
        project: ProjectKeyConfig,
        classified: ClassifiedError,
        event_at: _dt.datetime,
        *,
        mark_status: str | None = None,
        cooldown_seconds: float | None = None,
        cooldown_source: str | None = None,
    ) -> None:
        event_iso = _format_utc(event_at, with_micros=True)

        def _mut(state: dict[str, Any], now: _dt.datetime) -> bool:
            slot = state["projects"][project.slot_id]
            if slot.get("key_fingerprint") != project.key_fingerprint:
                return False

            existing_updated = _parse_utc(slot.get("last_state_updated_at"))
            if existing_updated is not None and existing_updated > event_at:
                return False

            slot["last_error_category"] = classified.category.value
            slot["last_error_at"] = _format_utc(event_at)
            if classified.retry_after_seconds is not None:
                slot["last_retry_delay_seconds"] = round(classified.retry_after_seconds, 2)
            slot["last_state_updated_at"] = event_iso

            if mark_status == "invalid_credentials":
                slot["status"] = "invalid_credentials"
                slot["retry_after"] = None
                slot["retry_after_source"] = None
            elif mark_status in ("daily_quota_exhausted", "rate_limited"):
                delay = cooldown_seconds if cooldown_seconds is not None else self._estimated_daily_cooldown_s
                retry_at = now + _dt.timedelta(seconds=max(1.0, delay))
                # Do not shorten an existing unexpired daily cooldown written concurrently.
                if (
                    mark_status == "rate_limited"
                    and slot.get("status") == "daily_quota_exhausted"
                    and (_parse_utc(slot.get("retry_after")) or now) > now
                ):
                    return True
                slot["status"] = mark_status
                slot["retry_after"] = _format_utc(retry_at)
                slot["retry_after_source"] = cooldown_source or "estimated_fallback"

            return True

        self._with_state_tx(_mut)

    # ------------------------------------------------------------------
    # Backoff helpers
    # ------------------------------------------------------------------

    def _compute_backoff(self, classified: ClassifiedError, attempt: int) -> float:
        if classified.category in (
            ErrorCategory.RPM_LIMITED,
            ErrorCategory.TPM_LIMITED,
            ErrorCategory.RATE_LIMITED,
        ):
            if classified.retry_after_seconds is not None:
                return min(classified.retry_after_seconds + self._jitter_fn(), self._max_rpm_sleep_s)
            base = min(2.0 ** (attempt + 1), 30.0)
            return min(base + self._jitter_fn(), self._max_rpm_sleep_s)
        # SERVICE_OVERLOAD / NETWORK_TIMEOUT: bounded exponential backoff with jitter.
        if classified.retry_after_seconds is not None:
            return min(classified.retry_after_seconds + self._jitter_fn(), self._max_overload_sleep_s)
        base = min(2.0 ** attempt, self._max_overload_sleep_s)
        return min(base + self._jitter_fn(), self._max_overload_sleep_s)

    def _build_all_unavailable_error(
        self,
        snapshot: dict[str, Any],
        last_error: Exception | None,
    ) -> AllProjectsUnavailableError:
        now = _utc_now(self._now_fn)
        earliest_dt: _dt.datetime | None = None
        earliest_source: str | None = None
        for proj in self._allowed_projects():
            slot = snapshot.get("projects", {}).get(proj.slot_id, {})
            if slot.get("status") not in ("daily_quota_exhausted", "rate_limited"):
                continue
            retry_dt = _parse_utc(slot.get("retry_after"))
            if retry_dt is not None and retry_dt > now:
                if earliest_dt is None or retry_dt < earliest_dt:
                    earliest_dt = retry_dt
                    earliest_source = slot.get("retry_after_source")

        earliest_iso = _format_utc(earliest_dt) if earliest_dt is not None else None
        msg = f"All configured Gemini projects are unavailable for model {self.model_name}."
        if earliest_iso:
            label = "provider-confirmed" if earliest_source == "provider_confirmed" else "estimated fallback"
            msg += f" Earliest retry after: {earliest_iso} ({label})."
        if last_error is not None:
            msg += f" Last error: {self.sanitize_text(f'{type(last_error).__name__}: {last_error}')}"
        return AllProjectsUnavailableError(
            msg,
            earliest_retry_after=earliest_iso,
            earliest_retry_source=earliest_source,
        )

    # ------------------------------------------------------------------
    # Public execution & observability API
    # ------------------------------------------------------------------

    def generate_content(
        self,
        *,
        contents: list[Any],
        config: genai_types.GenerateContentConfig,
    ) -> Any:
        """Execute a stateless Gemini ``generate_content`` call with safe failover.

        Locks are NEVER held while waiting on the network or sleeping for backoff.
        """
        attempted: set[str] = set()
        last_exc: Exception | None = None
        last_snapshot: dict[str, Any] = {}

        while True:
            project, snapshot = self._pick_next_project(attempted)
            last_snapshot = snapshot
            if project is None:
                if last_exc is not None and not attempted:
                    raise SanitizedGeminiError(ErrorCategory.OTHER, self.sanitize_text(str(last_exc)))
                raise self._build_all_unavailable_error(last_snapshot, last_exc)

            attempted.add(project.slot_id)
            client = self._get_client(project)

            for attempt in range(self._max_retries_per_project + 1):
                try:
                    response = client.models.generate_content(
                        model=self.model_name,
                        contents=contents,
                        config=config,
                    )
                    self._record_success(project, _utc_now(self._now_fn))
                    return response
                except Exception as exc:
                    event_at = _utc_now(self._now_fn)
                    classified = classify_gemini_error(exc)
                    safe_msg = self.sanitize_text(f"{type(exc).__name__}: {exc}")
                    last_exc = SanitizedGeminiError(
                        classified.category,
                        safe_msg,
                        status_code=classified.status_code,
                    )

                    # Invalid request / unknown error: fail immediately, never rotate.
                    if classified.category in (ErrorCategory.INVALID_REQUEST, ErrorCategory.OTHER):
                        self._record_failure(project, classified, event_at)
                        raise last_exc from None

                    # Invalid credentials: mark misconfigured and fail over immediately.
                    if classified.category == ErrorCategory.INVALID_CREDENTIALS:
                        self._record_failure(
                            project,
                            classified,
                            event_at,
                            mark_status="invalid_credentials",
                        )
                        logger.warning(
                            "Gemini %s marked invalid_credentials; failing over if available.",
                            project.slot_id,
                        )
                        break

                    # Daily quota exhausted: persist cooldown and fail over immediately.
                    if classified.category == ErrorCategory.DAILY_QUOTA_EXHAUSTED:
                        if classified.retry_after_seconds is not None:
                            cooldown = classified.retry_after_seconds
                            source = "provider_confirmed"
                        else:
                            cooldown = self._estimated_daily_cooldown_s
                            source = "estimated_fallback"
                        self._record_failure(
                            project,
                            classified,
                            event_at,
                            mark_status="daily_quota_exhausted",
                            cooldown_seconds=cooldown,
                            cooldown_source=source,
                        )
                        logger.warning(
                            "Gemini %s daily quota exhausted (cooldown %.0fs, %s); failing over if available.",
                            project.slot_id,
                            cooldown,
                            source,
                        )
                        break

                    # RPM / TPM / ambiguous 429: bounded short backoff, never daily disable.
                    if classified.category in (
                        ErrorCategory.RPM_LIMITED,
                        ErrorCategory.TPM_LIMITED,
                        ErrorCategory.RATE_LIMITED,
                    ):
                        self._record_failure(project, classified, event_at)
                        if attempt < self._max_retries_per_project:
                            sleep_s = self._compute_backoff(classified, attempt)
                            logger.warning(
                                "Gemini %s %s (attempt %d/%d): retrying in %.1fs (%s)",
                                project.slot_id,
                                classified.category.value,
                                attempt + 1,
                                self._max_retries_per_project + 1,
                                sleep_s,
                                safe_msg,
                            )
                            self._sleep_fn(sleep_s)
                            continue

                        # Retries exhausted on this project: apply only a SHORT cooldown
                        # and fail over if rotation is enabled.
                        if self.rotation_enabled:
                            if classified.retry_after_seconds is not None:
                                short_cd = min(classified.retry_after_seconds, DEFAULT_MAX_RATE_LIMIT_COOLDOWN_SECONDS)
                                cd_source = "provider_confirmed"
                            else:
                                short_cd = self._estimated_rate_limit_cooldown_s
                                cd_source = "estimated_fallback"
                            self._record_failure(
                                project,
                                classified,
                                _utc_now(self._now_fn),
                                mark_status="rate_limited",
                                cooldown_seconds=short_cd,
                                cooldown_source=cd_source,
                            )
                            logger.warning(
                                "Gemini %s %s retries exhausted; short cooldown %.0fs (%s), trying next project.",
                                project.slot_id,
                                classified.category.value,
                                short_cd,
                                cd_source,
                            )
                            break
                        raise last_exc from None

                    # SERVICE_OVERLOAD / NETWORK_TIMEOUT: bounded backoff, then try next project.
                    self._record_failure(project, classified, event_at)
                    if attempt < self._max_retries_per_project:
                        sleep_s = self._compute_backoff(classified, attempt)
                        logger.warning(
                            "Gemini %s %s (attempt %d/%d): retrying in %.1fs (%s)",
                            project.slot_id,
                            classified.category.value,
                            attempt + 1,
                            self._max_retries_per_project + 1,
                            sleep_s,
                            safe_msg,
                        )
                        self._sleep_fn(sleep_s)
                        continue
                    if self.rotation_enabled and len(attempted) < len(self._allowed_projects()):
                        logger.warning(
                            "Gemini %s %s retries exhausted; trying next project.",
                            project.slot_id,
                            classified.category.value,
                        )
                        break
                    raise last_exc from None

    def probe_all_projects(self, *, max_output_tokens: int = 16) -> dict[str, Any]:
        """Perform one minimal harmless generation probe per configured project.

        Updates persistent state atomically from live provider responses (never prints
        or returns API keys or raw fingerprints) so stale cached cooldowns are refreshed.
        """
        results: list[dict[str, Any]] = []
        for proj in self.projects:
            client = self._get_client(proj)
            t0 = time.perf_counter()
            try:
                resp = client.models.generate_content(
                    model=self.model_name,
                    contents="Say READY",
                    config=genai_types.GenerateContentConfig(
                        max_output_tokens=max_output_tokens,
                        temperature=0.0,
                    ),
                )
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                self._record_success(proj, _utc_now(self._now_fn))
                text_ok = bool((getattr(resp, "text", None) or "").strip())
                results.append(
                    {
                        "slot_id": proj.slot_id,
                        "status": "available",
                        "eligible": True,
                        "latency_ms": latency_ms,
                        "text_returned": text_ok,
                        "retry_after": None,
                        "retry_after_source": None,
                    }
                )
            except Exception as exc:
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                event_at = _utc_now(self._now_fn)
                classified = classify_gemini_error(exc)
                if classified.category == ErrorCategory.DAILY_QUOTA_EXHAUSTED:
                    cooldown = (
                        classified.retry_after_seconds
                        if classified.retry_after_seconds is not None
                        else self._estimated_daily_cooldown_s
                    )
                    src = "provider_confirmed" if classified.retry_after_seconds is not None else "estimated_fallback"
                    self._record_failure(
                        proj,
                        classified,
                        event_at,
                        mark_status="daily_quota_exhausted",
                        cooldown_seconds=cooldown,
                        cooldown_source=src,
                    )
                elif classified.category == ErrorCategory.INVALID_CREDENTIALS:
                    self._record_failure(
                        proj,
                        classified,
                        event_at,
                        mark_status="invalid_credentials",
                    )
                else:
                    self._record_failure(proj, classified, event_at)
                results.append(
                    {
                        "slot_id": proj.slot_id,
                        "status": classified.category.value,
                        "eligible": False,
                        "latency_ms": latency_ms,
                        "text_returned": False,
                        "http_status": classified.status_code,
                        "retry_after_source": classified.retry_after_source,
                    }
                )
        status = self.get_status()
        for p in status.get("projects", []):
            p.pop("key_fingerprint", None)
        return {"probed": results, "summary": status}

    def get_status(self) -> dict[str, Any]:
        """Return a safe, credential-free status snapshot."""
        snapshot: dict[str, Any] = {}

        def _mut(state: dict[str, Any], _now: _dt.datetime) -> bool:
            snapshot["state"] = json.loads(json.dumps(state))
            return False

        self._with_state_tx(_mut)
        state = snapshot["state"]
        now = _utc_now(self._now_fn)
        projects_out: list[dict[str, Any]] = []
        available_count = 0
        for proj in self.projects:
            slot = state.get("projects", {}).get(proj.slot_id, {})
            eligible = self._is_slot_eligible(slot, now)
            if eligible:
                available_count += 1
            projects_out.append(
                {
                    "slot_id": proj.slot_id,
                    "status": slot.get("status", "available"),
                    "eligible": eligible,
                    "key_fingerprint": proj.key_fingerprint,
                    "retry_after": slot.get("retry_after"),
                    "retry_after_source": slot.get("retry_after_source"),
                    "last_success_at": slot.get("last_success_at"),
                    "last_error_category": slot.get("last_error_category"),
                    "last_error_at": slot.get("last_error_at"),
                }
            )
        return {
            "model": self.model_name,
            "configured_projects": len(self.projects),
            "available_projects": available_count,
            "active_key": state.get("active_key"),
            "rotation_enabled": self.rotation_enabled,
            "persistent_state_enabled": self._persist_state,
            "persistent_state_loaded": self._state_loaded,
            "projects": projects_out,
        }

    def format_status(self) -> str:
        """Render a human-readable, credential-free status summary."""
        info = self.get_status()
        lines = [
            "Gemini API Manager",
            "",
            f"Model: {info['model']}",
            f"Configured projects: {info['configured_projects']}",
            f"Available projects: {info['available_projects']}",
            "",
        ]
        for proj in info["projects"]:
            num = proj["slot_id"].replace("project_", "Project ")
            status = proj["status"].replace("_", " ").capitalize()
            if proj["slot_id"] == info["active_key"] and proj["eligible"]:
                status = "Active"
            detail = ""
            if proj["retry_after"]:
                src = (
                    "provider-confirmed"
                    if proj["retry_after_source"] == "provider_confirmed"
                    else "estimated fallback"
                )
                detail = f" (retry after {proj['retry_after']}, {src})"
            lines.append(f"{num}: {status}{detail}")
        lines.extend(
            [
                "",
                f"Automatic rotation: {'Enabled' if info['rotation_enabled'] else 'Disabled'}",
                f"Persistent state: {'Loaded' if info['persistent_state_loaded'] else 'Default'}",
            ]
        )
        return "\n".join(lines)
