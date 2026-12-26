"""Unit tests for server/resources.py."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from server import resources  # noqa: E402


def test_all_four_official_documents_registered_and_readable():
    assert len(resources.RESOURCE_SPECS) == 4
    expected_uris = {
        "policy://incident-severity-and-response",
        "policy://production-change",
        "runbook://checkout",
        "runbook://payments",
    }
    assert {spec.uri for spec in resources.RESOURCE_SPECS} == expected_uris
    for spec in resources.RESOURCE_SPECS:
        content = resources.read_resource(spec.uri)
        disk = (REPO_ROOT / "data" / "docs" / spec.filename).read_text(encoding="utf-8")
        assert content == disk
        assert len(content) > 500


def test_unknown_and_traversal_uris_rejected():
    with pytest.raises(ValueError, match="Unknown resource URI"):
        resources.read_resource("policy://../../.env")
    with pytest.raises(ValueError, match="Unknown resource URI"):
        resources.read_resource("file:///etc/passwd")
