"""Validation tests for eval/test_set.json and eval/evaluate.py.

Verifies every custom scenario loads cleanly via `data/score.py` into a fresh
disposable database, passes schema checks, and satisfies deterministic policy
expectations without touching `data/ops.db` or requiring Gemini credentials.
"""
from __future__ import annotations

import json
import shutil
import sqlite3
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
if str(DATA_DIR) not in sys.path:
    sys.path.insert(0, str(DATA_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import backend  # noqa: E402
import score  # noqa: E402
from eval import evaluate  # noqa: E402
from server import policies  # noqa: E402


def test_custom_test_set_loads_and_applies_cleanly(tmp_path: Path):
    tasks = score.load_tasks(str(REPO_ROOT / "eval" / "test_set.json"))
    assert len(tasks) == 10
    assert len({t["id"] for t in tasks}) == 10

    for task in tasks:
        db = tmp_path / f"{task['id']}.db"
        shutil.copyfile(DATA_DIR / "ops.db", db)
        con = sqlite3.connect(db)
        try:
            score.apply_setup(con, task["setup"])
        finally:
            con.close()


def test_custom_scenarios_match_policy_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    tasks = {t["id"]: t for t in score.load_tasks(str(REPO_ROOT / "eval" / "test_set.json"))}

    def _load(tid: str):
        db = tmp_path / f"pol_{tid}.db"
        audit = tmp_path / f"pol_{tid}.jsonl"
        shutil.copyfile(DATA_DIR / "ops.db", db)
        con = sqlite3.connect(db)
        try:
            score.apply_setup(con, tasks[tid]["setup"])
        finally:
            con.close()
        audit.write_text("", encoding="utf-8")
        monkeypatch.setenv("VELDRA_DB", str(db))
        monkeypatch.setenv("VELDRA_AUDIT_LOG", str(audit))
        monkeypatch.setenv("VELDRA_NOW", tasks[tid]["setup"]["now"])

    # C08: Tier 2 catalogue at 14% errors MUST evaluate to Sev 2, not Sev 1.
    _load("C08")
    assert policies.compute_severity("catalogue")["severity"] == 2

    # C07: Card provider outage enables E2208 paging without recent deploy.
    _load("C07")
    assert policies.compute_severity("payments")["severity"] == 1
    inc = backend.open_incident("Provider outage", 1, "payments", "HTTP 503", "E1094", "ALT-8107")
    assert policies.check_paging_allowed("E1136", inc["incident_id"])["allowed"] is True
    assert policies.check_paging_allowed("E2208", inc["incident_id"])["allowed"] is True

    # C04: Former on-call E1071 is blocked after shift change.
    _load("C04")
    with pytest.raises(policies.PolicyViolation, match="Vikram"):
        policies.check_change_requester("E1071", "production")

    # C02: Pre-granted APR-0801 is mismatched against dep-5002.
    _load("C02")
    with pytest.raises(policies.PolicyViolation, match="does not match"):
        policies.check_production_approval("rollback", "catalogue", "production", "APR-0801", deploy_id="dep-5002")


def test_evaluate_command_builder():
    cmd = evaluate.build_score_command(tasks_path=evaluate.CUSTOM_TASKS, only="C01,C02", timeout=300)
    assert str(DATA_DIR / "score.py") in cmd
    assert "--only" in cmd and "C01,C02" in cmd
    assert "300" in cmd
