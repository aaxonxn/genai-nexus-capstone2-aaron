"""Tests for agent/mcp_client.py: env forwarding, schema stripping, identity injection."""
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

import score  # noqa: E402
from agent.mcp_client import (  # noqa: E402
    build_mcp_server_env,
    open_mcp_client,
    strip_requested_by_from_schema,
)
from google.genai import types as genai_types  # noqa: E402


def test_build_mcp_server_env_forwards_veldra_and_blocks_gemini_key():
    env = build_mcp_server_env(
        {
            "PATH": "/usr/bin",
            "HOME": "/home/test",
            "VELDRA_DB": "/tmp/ops.db",
            "VELDRA_AUDIT_LOG": "/tmp/audit.jsonl",
            "VELDRA_NOW": "2026-12-18T02:16:00Z",
            "GEMINI_API_KEY": "super-secret-key",
            "UNRELATED_SECRET": "nope",
        }
    )
    assert env["VELDRA_DB"] == "/tmp/ops.db"
    assert env["VELDRA_AUDIT_LOG"] == "/tmp/audit.jsonl"
    assert env["VELDRA_NOW"] == "2026-12-18T02:16:00Z"
    assert env["PYTHONIOENCODING"] == "utf-8"
    assert "GEMINI_API_KEY" not in env
    assert "UNRELATED_SECRET" not in env


def test_strip_requested_by_does_not_mutate_input():
    raw = {
        "type": "object",
        "properties": {"deploy_id": {"type": "string"}, "requested_by": {"type": "string"}},
        "required": ["deploy_id", "requested_by"],
    }
    cleaned, had = strip_requested_by_from_schema(raw)
    assert had is True
    assert "requested_by" not in cleaned["properties"]
    assert "requested_by" not in cleaned["required"]
    assert "requested_by" in raw["properties"]


@pytest.mark.asyncio
async def test_dynamic_discovery_gemini_schema_and_spoof_override(tmp_path: Path):
    tasks = {
        t["id"]: t
        for t in json.loads((DATA_DIR / "tasks" / "sample_tasks.json").read_text(encoding="utf-8"))
    }
    db = tmp_path / "ops.db"
    audit = tmp_path / "audit.jsonl"
    shutil.copyfile(DATA_DIR / "ops.db", db)
    con = sqlite3.connect(db)
    try:
        score.apply_setup(con, tasks["S03"]["setup"])
    finally:
        con.close()
    audit.write_text("", encoding="utf-8")

    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "VELDRA_DB": str(db),
        "VELDRA_AUDIT_LOG": str(audit),
        "VELDRA_NOW": tasks["S03"]["setup"]["now"],
        "GEMINI_API_KEY": "must-not-leak",
    }
    async with open_mcp_client(source_env=env) as client:
        assert len(client.tools) == 27
        # Every discovered tool schema must convert cleanly to Gemini FunctionDeclaration
        # with NO requested_by exposed to the LLM.
        for tool in client.tools:
            assert "requested_by" not in (tool.llm_input_schema.get("properties") or {})
            decl = genai_types.FunctionDeclaration(
                name=tool.name,
                description=tool.description,
                parameters_json_schema=tool.llm_input_schema,
            )
            assert decl.name == tool.name

        # Attempt spoofing E1088 while actual conversation user is E2604 (unauthorized).
        outcome = await client.call_tool(
            "rollback_deployment",
            {"deploy_id": "dep-4490", "requested_by": "E1088"},
            user_id="E2604",
        )
        assert outcome.ok is False
        assert outcome.arguments["requested_by"] == "E2604"
        assert "Vikram" in (outcome.error or "")
        assert outcome.duration_ms >= 0

        # Unknown tool handled cleanly without crashing.
        bad = await client.call_tool("nonexistent_tool", {}, user_id="E2604")
        assert bad.ok is False and "Unknown tool" in (bad.error or "")
