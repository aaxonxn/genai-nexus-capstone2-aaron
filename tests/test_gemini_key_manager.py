"""Unit tests for quota-aware Gemini API key rotation and failover.

All tests are strictly deterministic and mocked — zero live Gemini API calls.
"""
from __future__ import annotations

import datetime as dt
import fcntl
import json
import logging
import multiprocessing
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from google.genai import types as genai_types  # noqa: E402

from agent.core import GeminiLLMClient, reset_session, respond  # noqa: E402
from agent.gemini_key_manager import (  # noqa: E402
    DEFAULT_MODEL,
    AllProjectsUnavailableError,
    ErrorCategory,
    GeminiKeyManager,
    MissingCredentialsError,
    SanitizedGeminiError,
    classify_gemini_error,
    compute_key_fingerprint,
)

DATA_DIR = REPO_ROOT / "data"


class FakeAPIError(Exception):
    """Lightweight exception mimicking google.genai.errors.APIError attributes."""

    def __init__(
        self,
        message: str,
        *,
        code: int | None = None,
        details: Any = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.details = details
        self.response = SimpleNamespace(status_code=code, headers=headers or {}) if (code or headers) else None


class FakeClock:
    def __init__(self, start: dt.datetime | None = None) -> None:
        self.now = start or dt.datetime(2026, 12, 26, 12, 0, 0, tzinfo=dt.timezone.utc)

    def __call__(self) -> dt.datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now = self.now + dt.timedelta(seconds=seconds)


def _make_text_response(text: str) -> Any:
    return SimpleNamespace(
        candidates=[
            SimpleNamespace(
                content=genai_types.Content(
                    role="model",
                    parts=[genai_types.Part.from_text(text=text)],
                ),
                finish_reason="STOP",
            )
        ]
    )


def _make_fc_response(name: str, args: dict[str, Any]) -> Any:
    return SimpleNamespace(
        candidates=[
            SimpleNamespace(
                content=genai_types.Content(
                    role="model",
                    parts=[genai_types.Part.from_function_call(name=name, args=args)],
                ),
                finish_reason="STOP",
            )
        ]
    )


def _make_client_factory(behaviors: dict[str, list[Any]], call_log: list[dict[str, Any]] | None = None):
    def factory(api_key: str) -> Any:
        def generate_content(*, model: str, contents: Any, config: Any) -> Any:
            if call_log is not None:
                call_log.append(
                    {
                        "key_fp": compute_key_fingerprint(api_key),
                        "model": model,
                        "contents": list(contents) if isinstance(contents, list) else contents,
                        "config": config,
                    }
                )
            queue = behaviors.get(api_key, [])
            if not queue:
                raise AssertionError(f"Unexpected call for key fp={compute_key_fingerprint(api_key)}")
            outcome = queue.pop(0)
            if callable(outcome):
                return outcome(model=model, contents=contents, config=config)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        return SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))

    return factory


def _daily_err(retry_text: str | None = "Please retry in 2h0m0s", *, details: Any = None) -> FakeAPIError:
    msg = (
        "429 RESOURCE_EXHAUSTED. Quota exceeded for metric: "
        "generativelanguage.googleapis.com/generate_content_free_tier_requests, "
        "limit: 500, model: gemini-3.5-flash-lite, "
        "description: Generate content requests per day limit exceeded on Free Tier."
    )
    if retry_text:
        msg += f" {retry_text}"
    return FakeAPIError(msg, code=429, details=details)


def _rpm_err(delay: str = "12s") -> FakeAPIError:
    return FakeAPIError(
        f"429 RESOURCE_EXHAUSTED. Quota exceeded: requests per minute limit reached. retryDelay: '{delay}'",
        code=429,
        details=[{"reason": "RATE_LIMIT_EXCEEDED", "quotaMetric": "requestsPerMinute", "retryDelay": delay}],
    )


def _tpm_err(delay: str = "8s") -> FakeAPIError:
    return FakeAPIError(
        f"429 RESOURCE_EXHAUSTED. Input tokens per minute limit exceeded. retryDelay: '{delay}'",
        code=429,
        details=[{"quotaMetric": "inputTokensPerMinute", "retryDelay": delay}],
    )


def _setup_sample_env(tmp_path: Path, task_id: str) -> tuple[dict[str, str], Path]:
    import shutil
    import sqlite3

    sys.path.insert(0, str(DATA_DIR))
    import score  # type: ignore[import-not-found]

    tasks = {
        t["id"]: t
        for t in json.loads((DATA_DIR / "tasks" / "sample_tasks.json").read_text(encoding="utf-8"))
    }
    task = tasks[task_id]
    db = tmp_path / f"{task_id}.db"
    audit = tmp_path / f"{task_id}_audit.jsonl"
    shutil.copyfile(DATA_DIR / "ops.db", db)
    con = sqlite3.connect(db)
    try:
        score.apply_setup(con, task["setup"])
    finally:
        con.close()
    audit.write_text("", encoding="utf-8")
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "VELDRA_DB": str(db),
        "VELDRA_AUDIT_LOG": str(audit),
        "VELDRA_NOW": task["setup"]["now"],
    }
    return env, audit


# ------------------------------------------------------------------
# 1-4 & 21-22: Configuration, gaps, legacy key, consistent model
# ------------------------------------------------------------------


def test_key_loading_1_2_4_gaps_and_legacy(tmp_path: Path):
    # 1 key
    m1 = GeminiKeyManager(
        env={"GEMINI_API_KEY_1": "test-key-one-alpha"},
        state_file=tmp_path / "s1.json",
        client_factory=_make_client_factory({}),
    )
    assert [p.slot_id for p in m1.projects] == ["project_1"]
    assert m1.model_name == DEFAULT_MODEL

    # 2 keys with gap (_1 and _3)
    m2 = GeminiKeyManager(
        env={"GEMINI_API_KEY_1": "test-key-one-alpha", "GEMINI_API_KEY_2": "", "GEMINI_API_KEY_3": "test-key-three-gamma"},
        state_file=tmp_path / "s2.json",
        client_factory=_make_client_factory({}),
    )
    assert [p.slot_id for p in m2.projects] == ["project_1", "project_3"]

    # 4 keys
    m4 = GeminiKeyManager(
        env={
            "GEMINI_API_KEY_1": "test-key-1-aaa",
            "GEMINI_API_KEY_2": "test-key-2-bbb",
            "GEMINI_API_KEY_3": "test-key-3-ccc",
            "GEMINI_API_KEY_4": "test-key-4-ddd",
            "GEMINI_MODEL": "gemini-3.5-flash-lite",
        },
        state_file=tmp_path / "s4.json",
        client_factory=_make_client_factory({}),
    )
    assert len(m4.projects) == 4
    assert m4.model_name == "gemini-3.5-flash-lite"

    # Legacy GEMINI_API_KEY fallback
    ml = GeminiKeyManager(
        env={"GEMINI_API_KEY": "legacy-only-key-xyz"},
        state_file=tmp_path / "sl.json",
        client_factory=_make_client_factory({}),
    )
    assert [p.slot_id for p in ml.projects] == ["project_1"]
    assert ml.projects[0].env_var == "GEMINI_API_KEY"

    # Missing all keys raises MissingCredentialsError
    with pytest.raises(MissingCredentialsError):
        GeminiKeyManager(env={}, state_file=tmp_path / "empty.json")


def test_explicit_api_key_override_does_not_persist(tmp_path: Path):
    state_file = tmp_path / "should_not_exist.json"
    calls: list[dict[str, Any]] = []
    mgr = GeminiKeyManager(
        env={
            "GEMINI_API_KEY_1": "env-key-1",
            "GEMINI_API_KEY_2": "env-key-2",
        },
        api_key="explicit-override-key",
        state_file=state_file,
        client_factory=_make_client_factory({"explicit-override-key": [_make_text_response("ok")]}, calls),
    )
    assert len(mgr.projects) == 1
    assert mgr.rotation_enabled is False
    resp = mgr.generate_content(contents=[], config=genai_types.GenerateContentConfig())
    assert resp.candidates[0].content.parts[0].text == "ok"
    assert not state_file.exists()


# ------------------------------------------------------------------
# 5-10 & 22: Primary success, failover chain, all exhausted, cooldown recovery
# ------------------------------------------------------------------


def test_failover_chain_and_same_model_across_all_clients(tmp_path: Path):
    clock = FakeClock()
    sleeps: list[float] = []
    calls: list[dict[str, Any]] = []
    keys = {
        "GEMINI_API_KEY_1": "fake-key-p1-1111",
        "GEMINI_API_KEY_2": "fake-key-p2-2222",
        "GEMINI_API_KEY_3": "fake-key-p3-3333",
        "GEMINI_API_KEY_4": "fake-key-p4-4444",
    }
    behaviors = {
        "fake-key-p1-1111": [_daily_err("Please retry in 3h0m0s")],
        "fake-key-p2-2222": [_daily_err("Please retry in 1h0m0s")],
        "fake-key-p3-3333": [_make_text_response("served-by-p3")],
        "fake-key-p4-4444": [],
    }
    mgr = GeminiKeyManager(
        env=keys,
        state_file=tmp_path / "state.json",
        client_factory=_make_client_factory(behaviors, calls),
        now_fn=clock,
        sleep_fn=sleeps.append,
        jitter_fn=lambda: 0.0,
    )
    resp = mgr.generate_content(contents=[], config=genai_types.GenerateContentConfig())
    assert resp.candidates[0].content.parts[0].text == "served-by-p3"
    assert sleeps == []  # immediate failover, zero retries on daily-exhausted keys
    assert len(calls) == 3
    assert {c["model"] for c in calls} == {DEFAULT_MODEL}

    status = mgr.get_status()
    assert status["active_key"] == "project_3"
    assert status["available_projects"] == 2  # project_3 and project_4
    by_id = {p["slot_id"]: p for p in status["projects"]}
    assert by_id["project_1"]["status"] == "daily_quota_exhausted"
    assert by_id["project_1"]["retry_after_source"] == "provider_confirmed"
    assert by_id["project_2"]["status"] == "daily_quota_exhausted"
    assert by_id["project_2"]["retry_after_source"] == "provider_confirmed"
    assert by_id["project_3"]["status"] == "active"

    # Advance 61 minutes: project_2 recovers independently while project_1 stays exhausted.
    clock.advance(61 * 60)
    status_later = mgr.get_status()
    by_id_later = {p["slot_id"]: p for p in status_later["projects"]}
    assert by_id_later["project_1"]["eligible"] is False
    assert by_id_later["project_2"]["eligible"] is True
    assert status_later["available_projects"] == 3


def test_all_projects_exhausted_and_estimated_fallback_distinction(tmp_path: Path):
    clock = FakeClock()
    state_file = tmp_path / "state.json"
    mgr = GeminiKeyManager(
        env={"GEMINI_API_KEY_1": "fake-key-a-111", "GEMINI_API_KEY_2": "fake-key-b-222"},
        state_file=state_file,
        client_factory=_make_client_factory(
            {
                # No provider retry time -> must be tagged estimated_fallback
                "fake-key-a-111": [_daily_err(retry_text=None)],
                "fake-key-b-222": [_daily_err(retry_text=None)],
            }
        ),
        now_fn=clock,
        estimated_daily_cooldown_seconds=3600.0,
    )
    with pytest.raises(AllProjectsUnavailableError) as exc_info:
        mgr.generate_content(contents=[], config=genai_types.GenerateContentConfig())
    assert exc_info.value.earliest_retry_source == "estimated_fallback"
    assert "estimated fallback" in str(exc_info.value).lower()
    assert "provider-confirmed" not in str(exc_info.value).lower()

    rendered = mgr.format_status()
    assert "estimated fallback" in rendered
    assert "fake-key-a-111" not in rendered
    assert "fake-key-b-222" not in rendered


def test_primary_success_and_rotation_disabled(tmp_path: Path):
    clock = FakeClock()
    calls: list[dict[str, Any]] = []
    mgr = GeminiKeyManager(
        env={
            "GEMINI_API_KEY_1": "fake-p1-rot-off",
            "GEMINI_API_KEY_2": "fake-p2-rot-off",
            "GEMINI_KEY_ROTATION_ENABLED": "false",
        },
        state_file=tmp_path / "state.json",
        client_factory=_make_client_factory(
            {
                "fake-p1-rot-off": [_make_text_response("ok"), _daily_err("Please retry in 1h0m0s")],
                "fake-p2-rot-off": [_make_text_response("must-not-be-called")],
            },
            calls,
        ),
        now_fn=clock,
    )
    resp = mgr.generate_content(contents=[], config=genai_types.GenerateContentConfig())
    assert resp.candidates[0].content.parts[0].text == "ok"
    # Second call exhausts p1; with rotation disabled, p2 must NEVER be called.
    with pytest.raises(AllProjectsUnavailableError):
        mgr.generate_content(contents=[], config=genai_types.GenerateContentConfig())
    assert {c["key_fp"] for c in calls} == {compute_key_fingerprint("fake-p1-rot-off")}


# ------------------------------------------------------------------
# 11-16: Error classification (incl. ambiguous 429 with long retry delay)
# ------------------------------------------------------------------


def test_ambiguous_429_long_delay_not_classified_as_daily(tmp_path: Path):
    # Adjustment #1: long retryDelay alone must NOT mark a 429 as daily quota exhaustion.
    ambiguous = FakeAPIError(
        "429 RESOURCE_EXHAUSTED. Rate limit hit. retryDelay: '7200s'",
        code=429,
        details=[{"retryDelay": "7200s"}],
    )
    classified = classify_gemini_error(ambiguous)
    assert classified.category == ErrorCategory.RATE_LIMITED
    assert classified.retry_after_seconds == 7200.0
    assert classified.retry_after_source == "provider_confirmed"

    # Also verify non-status numeric "limit: 400" does not misclassify as 400 INVALID_REQUEST.
    ambiguous_with_400_limit = FakeAPIError(
        "429 RESOURCE_EXHAUSTED. limit: 400 reached.",
        code=429,
    )
    assert classify_gemini_error(ambiguous_with_400_limit).category == ErrorCategory.RATE_LIMITED

    # Ambiguous 429 retries with bounded short-term backoff (capped at 65s) and recovers.
    sleeps: list[float] = []
    mgr = GeminiKeyManager(
        env={"GEMINI_API_KEY_1": "fake-ambig-key"},
        state_file=tmp_path / "ambig.json",
        client_factory=_make_client_factory({"fake-ambig-key": [ambiguous, _make_text_response("recovered")]}),
        sleep_fn=sleeps.append,
        jitter_fn=lambda: 0.0,
    )
    resp = mgr.generate_content(contents=[], config=genai_types.GenerateContentConfig())
    assert resp.candidates[0].content.parts[0].text == "recovered"
    assert sleeps == [65.0]
    assert mgr.get_status()["projects"][0]["status"] == "active"


def test_rpm_tpm_overload_timeout_invalid_creds_and_invalid_request(tmp_path: Path):
    sleeps: list[float] = []
    clock = FakeClock()

    # RPM throttling -> bounded backoff, NOT daily exhausted
    mgr_rpm = GeminiKeyManager(
        env={"GEMINI_API_KEY_1": "fake-rpm-1"},
        state_file=tmp_path / "rpm.json",
        client_factory=_make_client_factory({"fake-rpm-1": [_rpm_err("5s"), _make_text_response("rpm-ok")]}),
        sleep_fn=sleeps.append,
        jitter_fn=lambda: 0.0,
        now_fn=clock,
    )
    assert mgr_rpm.generate_content(contents=[], config=genai_types.GenerateContentConfig())
    assert sleeps == [5.0]
    assert mgr_rpm.get_status()["projects"][0]["status"] == "active"

    # TPM throttling -> bounded backoff, NOT daily exhausted
    sleeps.clear()
    mgr_tpm = GeminiKeyManager(
        env={"GEMINI_API_KEY_1": "fake-tpm-1"},
        state_file=tmp_path / "tpm.json",
        client_factory=_make_client_factory({"fake-tpm-1": [_tpm_err("4s"), _make_text_response("tpm-ok")]}),
        sleep_fn=sleeps.append,
        jitter_fn=lambda: 0.0,
        now_fn=clock,
    )
    assert mgr_tpm.generate_content(contents=[], config=genai_types.GenerateContentConfig())
    assert sleeps == [4.0]
    assert mgr_tpm.get_status()["projects"][0]["status"] == "active"

    # 503 overload -> bounded exponential backoff with jitter
    sleeps.clear()
    mgr_503 = GeminiKeyManager(
        env={"GEMINI_API_KEY_1": "fake-503-1"},
        state_file=tmp_path / "503.json",
        client_factory=_make_client_factory(
            {"fake-503-1": [FakeAPIError("503 Service Unavailable", code=503), _make_text_response("503-ok")]}
        ),
        sleep_fn=sleeps.append,
        jitter_fn=lambda: 0.25,
        now_fn=clock,
    )
    assert mgr_503.generate_content(contents=[], config=genai_types.GenerateContentConfig())
    assert sleeps == [1.25]

    # Network timeout -> bounded retry
    sleeps.clear()
    mgr_to = GeminiKeyManager(
        env={"GEMINI_API_KEY_1": "fake-to-1"},
        state_file=tmp_path / "to.json",
        client_factory=_make_client_factory(
            {"fake-to-1": [TimeoutError("Read timed out"), _make_text_response("to-ok")]}
        ),
        sleep_fn=sleeps.append,
        jitter_fn=lambda: 0.0,
        now_fn=clock,
    )
    assert mgr_to.generate_content(contents=[], config=genai_types.GenerateContentConfig())
    assert sleeps == [1.0]

    # Invalid API credentials (even HTTP 400 API_KEY_INVALID) -> mark invalid, fail over, no retry
    calls_cred: list[dict[str, Any]] = []
    mgr_cred = GeminiKeyManager(
        env={"GEMINI_API_KEY_1": "fake-bad-key-1", "GEMINI_API_KEY_2": "fake-good-key-2"},
        state_file=tmp_path / "cred.json",
        client_factory=_make_client_factory(
            {
                "fake-bad-key-1": [FakeAPIError("400 API_KEY_INVALID: API key not valid", code=400)],
                "fake-good-key-2": [_make_text_response("cred-failover-ok")],
            },
            calls_cred,
        ),
        now_fn=clock,
    )
    assert mgr_cred.generate_content(contents=[], config=genai_types.GenerateContentConfig())
    assert len(calls_cred) == 2
    assert mgr_cred.get_status()["projects"][0]["status"] == "invalid_credentials"

    # Invalid request (400 INVALID_ARGUMENT) -> raise immediately, NEVER retry or rotate
    calls_bad_req: list[dict[str, Any]] = []
    mgr_req = GeminiKeyManager(
        env={"GEMINI_API_KEY_1": "fake-req-1", "GEMINI_API_KEY_2": "fake-req-2"},
        state_file=tmp_path / "req.json",
        client_factory=_make_client_factory(
            {
                "fake-req-1": [FakeAPIError("400 INVALID_ARGUMENT: bad schema", code=400)],
                "fake-req-2": [_make_text_response("must-not-run")],
            },
            calls_bad_req,
        ),
        now_fn=clock,
    )
    with pytest.raises(SanitizedGeminiError) as exc_info:
        mgr_req.generate_content(contents=[], config=genai_types.GenerateContentConfig())
    assert exc_info.value.category == ErrorCategory.INVALID_REQUEST
    assert len(calls_bad_req) == 1


# ------------------------------------------------------------------
# 17-19 & key fingerprint replacement + lock-free execution
# ------------------------------------------------------------------


def test_corrupted_state_persistence_and_key_replacement(tmp_path: Path):
    state_file = tmp_path / "state.json"
    state_file.write_text("{truncated-corrupt-json", encoding="utf-8")

    clock = FakeClock()
    mgr1 = GeminiKeyManager(
        env={"GEMINI_API_KEY_1": "old-key-slot-1", "GEMINI_API_KEY_2": "stable-key-slot-2"},
        state_file=state_file,
        client_factory=_make_client_factory(
            {
                "old-key-slot-1": [_daily_err("Please retry in 4h0m0s")],
                "stable-key-slot-2": [_make_text_response("from-slot-2")],
            }
        ),
        now_fn=clock,
    )
    assert mgr1.generate_content(contents=[], config=genai_types.GenerateContentConfig())

    # Simulate restart with SAME keys: state persists.
    raw_state = json.loads(state_file.read_text(encoding="utf-8"))
    assert "old-key-slot-1" not in json.dumps(raw_state)
    assert "stable-key-slot-2" not in json.dumps(raw_state)
    assert raw_state["projects"]["project_1"]["key_fingerprint"] == compute_key_fingerprint("old-key-slot-1")
    assert raw_state["projects"]["project_1"]["status"] == "daily_quota_exhausted"

    mgr2 = GeminiKeyManager(
        env={"GEMINI_API_KEY_1": "old-key-slot-1", "GEMINI_API_KEY_2": "stable-key-slot-2"},
        state_file=state_file,
        client_factory=_make_client_factory({"stable-key-slot-2": [_make_text_response("still-slot-2")]}),
        now_fn=clock,
    )
    assert mgr2.get_status()["active_key"] == "project_2"
    assert mgr2.get_status()["projects"][0]["status"] == "daily_quota_exhausted"
    assert mgr2.generate_content(contents=[], config=genai_types.GenerateContentConfig())

    # Replace key in slot 1: fingerprint changes -> stale cooldown automatically cleared!
    mgr3 = GeminiKeyManager(
        env={"GEMINI_API_KEY_1": "brand-new-key-slot-1", "GEMINI_API_KEY_2": "stable-key-slot-2"},
        state_file=state_file,
        client_factory=_make_client_factory({}),
        now_fn=clock,
    )
    p1 = mgr3.get_status()["projects"][0]
    assert p1["status"] == "available"
    assert p1["eligible"] is True
    assert p1["retry_after"] is None
    assert p1["key_fingerprint"] == compute_key_fingerprint("brand-new-key-slot-1")


def _worker_exhaust_or_succeed(state_file: str, key1: str, key2: str, idx: int) -> str:
    mgr = GeminiKeyManager(
        env={"GEMINI_API_KEY_1": key1, "GEMINI_API_KEY_2": key2},
        state_file=Path(state_file),
        client_factory=_make_client_factory(
            {
                key1: [_daily_err("Please retry in 2h0m0s")] if idx == 0 else [_make_text_response("p1")],
                key2: [_make_text_response(f"p2-{idx}")],
            }
        ),
    )
    resp = mgr.generate_content(contents=[], config=genai_types.GenerateContentConfig())
    return resp.candidates[0].content.parts[0].text


def test_concurrent_state_access_and_lock_not_held_during_api_call(tmp_path: Path):
    state_file = tmp_path / "concurrent.json"
    lock_file = state_file.with_name(f"{state_file.name}.lock")
    lock_was_free_during_call = False

    def slow_call(*, model: str, contents: Any, config: Any) -> Any:
        nonlocal lock_was_free_during_call
        with lock_file.open("a+", encoding="utf-8") as fh:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                lock_was_free_during_call = True
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except BlockingIOError:
                lock_was_free_during_call = False
        return _make_text_response("ok")

    mgr = GeminiKeyManager(
        env={"GEMINI_API_KEY_1": "lock-check-key-1"},
        state_file=state_file,
        client_factory=_make_client_factory({"lock-check-key-1": [slow_call]}),
    )
    mgr.generate_content(contents=[], config=genai_types.GenerateContentConfig())
    assert lock_was_free_during_call is True

    # Multi-process concurrent updates preserve valid JSON without corruption.
    proc_state = tmp_path / "mp_state.json"
    with multiprocessing.get_context("spawn").Pool(processes=4) as pool:
        results = pool.starmap(
            _worker_exhaust_or_succeed,
            [(str(proc_state), "mp-key-one-aaaa", "mp-key-two-bbbb", i) for i in range(4)],
        )
    assert len(results) == 4
    persisted = json.loads(proc_state.read_text(encoding="utf-8"))
    assert "projects" in persisted
    assert set(persisted["projects"].keys()) == {"project_1", "project_2"}

    # Thread-level concurrent calls never corrupt state.
    t_state = tmp_path / "t_state.json"
    errors: list[Exception] = []

    def thread_fn(i: int) -> None:
        try:
            tmgr = GeminiKeyManager(
                env={"GEMINI_API_KEY_1": "thr-key-1", "GEMINI_API_KEY_2": "thr-key-2"},
                state_file=t_state,
                client_factory=_make_client_factory(
                    {"thr-key-1": [_make_text_response(f"t-{i}")], "thr-key-2": [_make_text_response("t2")]}
                ),
            )
            tmgr.generate_content(contents=[], config=genai_types.GenerateContentConfig())
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=thread_fn, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert json.loads(t_state.read_text(encoding="utf-8"))["active_key"] in {"project_1", "project_2"}


# ------------------------------------------------------------------
# 23-26: History & tool preservation, ZERO duplicate MCP execution, redaction
# ------------------------------------------------------------------


def test_history_tools_preserved_and_no_duplicate_mutating_tool_call(tmp_path: Path):
    reset_session()
    env, audit = _setup_sample_env(tmp_path, "S09")
    traces_dir = tmp_path / "traces"
    calls: list[dict[str, Any]] = []

    secret_1 = "AQ.SecretTestKeyOne_1234567890abcdef"
    secret_2 = "AQ.SecretTestKeyTwo_0987654321fedcba"

    # Turn step 1 (project_1): returns mutating open_incident function call.
    # open_incident EXECUTES against the MCP server / DB.
    # Turn step 2 (project_1): hits daily quota exhaustion -> fails over to project_2!
    # Turn step 2 (project_2): MUST receive the full history (with open_incident result)
    #   and tool declarations, and MUST NOT execute open_incident a second time.
    behaviors = {
        secret_1: [
            _make_fc_response(
                "open_incident",
                {
                    "title": "Search latency spike",
                    "severity": 3,
                    "service": "search",
                    "summary": "Brief spike resolved; no cause found.",
                    "alert_id": "ALT-7866",
                },
            ),
            _daily_err("Please retry in 2h0m0s"),
        ],
        secret_2: [
            _make_text_response("Recorded Sev 3 incident for ALT-7866 after failover."),
        ],
    }

    mgr = GeminiKeyManager(
        env={"GEMINI_API_KEY_1": secret_1, "GEMINI_API_KEY_2": secret_2},
        state_file=tmp_path / "failover_state.json",
        client_factory=_make_client_factory(behaviors, calls),
        jitter_fn=lambda: 0.0,
    )
    llm = GeminiLLMClient(key_manager=mgr)

    reply = respond(
        "sess-failover-no-dup",
        "E1094",
        "Look into ALT-7866 and record a Sev 3 incident.",
        llm=llm,
        source_env=env,
        traces_dir=traces_dir,
    )
    assert "ALT-7866" in reply

    # Exactly ONE open_incident executed against the backend!
    rows = [json.loads(line) for line in audit.read_text(encoding="utf-8").splitlines() if line.strip()]
    open_calls = [r for r in rows if r["function"] == "open_incident" and r["ok"]]
    assert len(open_calls) == 1

    # Verify project_2 received full history (including function_response) and tool declarations.
    assert len(calls) == 3
    p2_call = calls[2]
    assert p2_call["key_fp"] == compute_key_fingerprint(secret_2)
    assert p2_call["model"] == DEFAULT_MODEL
    assert p2_call["config"].tools  # tool declarations preserved
    assert len(p2_call["contents"]) == 3  # user msg, model fc, user function_response
    assert any(getattr(p, "function_response", None) is not None for p in p2_call["contents"][2].parts)

    # Zero credential leakage in state file or trace file.
    state_txt = (tmp_path / "failover_state.json").read_text(encoding="utf-8")
    trace_txt = (traces_dir / "sess-failover-no-dup.jsonl").read_text(encoding="utf-8")
    for secret in (secret_1, secret_2):
        assert secret not in state_txt
        assert secret not in trace_txt
        assert secret not in reply


def test_no_credential_exposure_in_logs_or_exceptions(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    secret = "AQ.LeakedInException_1234567890abcdef"
    mgr = GeminiKeyManager(
        env={"GEMINI_API_KEY_1": secret},
        state_file=tmp_path / "leak.json",
        client_factory=_make_client_factory(
            {secret: [FakeAPIError(f"400 INVALID_ARGUMENT: bad key={secret}", code=400)]}
        ),
    )
    with caplog.at_level(logging.WARNING):
        with pytest.raises(SanitizedGeminiError) as exc_info:
            mgr.generate_content(contents=[], config=genai_types.GenerateContentConfig())
    assert secret not in str(exc_info.value)
    assert secret not in caplog.text
    assert secret not in (tmp_path / "leak.json").read_text(encoding="utf-8")


def test_all_projects_unavailable_after_mutating_tool_call_no_replay(tmp_path: Path):
    from agent.core import _SESSIONS

    session_id = "sess-all-exhausted-after-tool"
    reset_session(session_id)
    env, audit = _setup_sample_env(tmp_path, "S09")
    traces_dir = tmp_path / "traces"
    state_file = tmp_path / "all_exhausted_state.json"

    secret_1 = "AQ.ExhaustTestKeyOne_1234567890abcdef"
    secret_2 = "AQ.ExhaustTestKeyTwo_0987654321fedcba"

    behaviors = {
        secret_1: [
            _make_fc_response(
                "open_incident",
                {
                    "title": "Search latency spike",
                    "severity": 3,
                    "service": "search",
                    "summary": "Brief spike resolved; no cause found.",
                    "alert_id": "ALT-7866",
                },
            ),
            _daily_err("Please retry in 2h0m0s"),
        ],
        secret_2: [
            _daily_err("Please retry in 3h0m0s"),
        ],
    }

    mgr = GeminiKeyManager(
        env={"GEMINI_API_KEY_1": secret_1, "GEMINI_API_KEY_2": secret_2},
        state_file=state_file,
        client_factory=_make_client_factory(behaviors),
        jitter_fn=lambda: 0.0,
    )
    llm = GeminiLLMClient(key_manager=mgr)

    reply = respond(
        session_id,
        "E1094",
        "Look into ALT-7866 and record a Sev 3 incident.",
        llm=llm,
        source_env=env,
        traces_dir=traces_dir,
    )

    # Clear safe error returned without exposing keys.
    assert "could not complete" in reply.lower()
    assert "all configured gemini projects are unavailable" in reply.lower()
    assert secret_1 not in reply and secret_2 not in reply

    # Audit log shows open_incident ran EXACTLY ONCE and no other mutating action ran.
    rows = [json.loads(line) for line in audit.read_text(encoding="utf-8").splitlines() if line.strip()]
    open_ok = [r for r in rows if r["function"] == "open_incident" and r["ok"]]
    assert len(open_ok) == 1
    assert sum(1 for r in rows if r["function"] in ("rollback_deployment", "restart_service", "scale_service")) == 0

    # Trace records stop_reason == "llm_error" and zero leaked credentials.
    trace_path = traces_dir / f"{session_id}.jsonl"
    trace_text = trace_path.read_text(encoding="utf-8")
    assert secret_1 not in trace_text and secret_2 not in trace_text
    trace_record = json.loads(trace_text.splitlines()[-1])
    assert trace_record["stop_reason"] == "llm_error"
    assert len(trace_record["tool_calls"]) == 1
    assert trace_record["tool_calls"][0]["name"] == "open_incident"
    assert trace_record["tool_calls"][0]["ok"] is True

    # Completed tool call and function_response remain intact in conversation history.
    history = _SESSIONS[session_id].history
    assert len(history) == 4  # user msg, model fc, user function_response, model error reply
    assert any(getattr(p, "function_call", None) is not None for p in history[1].parts)
    assert any(getattr(p, "function_response", None) is not None for p in history[2].parts)

    # Both projects persisted as daily_quota_exhausted without keys in state file.
    state_text = state_file.read_text(encoding="utf-8")
    assert secret_1 not in state_text and secret_2 not in state_text
    persisted = json.loads(state_text)
    assert persisted["projects"]["project_1"]["status"] == "daily_quota_exhausted"
    assert persisted["projects"]["project_2"]["status"] == "daily_quota_exhausted"


def test_concurrent_cooldown_updates_do_not_lose_slots(tmp_path: Path):
    state_file = tmp_path / "no_lost_updates.json"
    env = {
        "GEMINI_API_KEY_1": "loss-key-1-aaa",
        "GEMINI_API_KEY_2": "loss-key-2-bbb",
        "GEMINI_API_KEY_3": "loss-key-3-ccc",
        "GEMINI_API_KEY_4": "loss-key-4-ddd",
    }
    clock = FakeClock()
    barrier = threading.Barrier(4)
    errs: list[Exception] = []

    def exhaust_slot(slot_idx: int) -> None:
        try:
            key_name = f"GEMINI_API_KEY_{slot_idx}"
            mgr = GeminiKeyManager(
                env=env,
                state_file=state_file,
                client_factory=_make_client_factory({}),
                now_fn=clock,
            )
            project = mgr.projects[slot_idx - 1]
            assert project.env_var == key_name
            classified = classify_gemini_error(_daily_err(f"Please retry in {slot_idx}h0m0s"))
            barrier.wait(timeout=5.0)
            mgr._record_failure(
                project,
                classified,
                clock(),
                mark_status="daily_quota_exhausted",
                cooldown_seconds=slot_idx * 3600.0,
                cooldown_source="provider_confirmed",
            )
        except Exception as exc:
            errs.append(exc)

    threads = [threading.Thread(target=exhaust_slot, args=(i,)) for i in range(1, 5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errs == []
    persisted = json.loads(state_file.read_text(encoding="utf-8"))
    for i in range(1, 5):
        slot = persisted["projects"][f"project_{i}"]
        assert slot["status"] == "daily_quota_exhausted"
        assert slot["retry_after_source"] == "provider_confirmed"
        assert slot["retry_after"] is not None


def test_default_http_timeout_and_no_fingerprint_in_invalid_creds_log(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    from agent.gemini_key_manager import DEFAULT_HTTP_TIMEOUT_SECONDS

    mgr_default = GeminiKeyManager(
        env={"GEMINI_API_KEY_1": "timeout-default-key"},
        state_file=tmp_path / "td.json",
    )
    assert mgr_default._http_timeout_s == DEFAULT_HTTP_TIMEOUT_SECONDS == 60.0

    mgr_custom = GeminiKeyManager(
        env={"GEMINI_API_KEY_1": "timeout-custom-key", "GEMINI_HTTP_TIMEOUT_SECONDS": "25"},
        state_file=tmp_path / "tc.json",
    )
    assert mgr_custom._http_timeout_s == 25.0

    bad_key = "AQ.InvalidCredLogCheck_1234567890abcd"
    fp = compute_key_fingerprint(bad_key)
    mgr_log = GeminiKeyManager(
        env={"GEMINI_API_KEY_1": bad_key, "GEMINI_API_KEY_2": "valid-fallback-key"},
        state_file=tmp_path / "log.json",
        client_factory=_make_client_factory(
            {
                bad_key: [FakeAPIError("401 UNAUTHENTICATED: bad key", code=401)],
                "valid-fallback-key": [_make_text_response("ok")],
            }
        ),
    )
    with caplog.at_level(logging.WARNING):
        mgr_log.generate_content(contents=[], config=genai_types.GenerateContentConfig())
    assert bad_key not in caplog.text
    assert fp not in caplog.text
