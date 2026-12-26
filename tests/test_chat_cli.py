"""Unit tests for chat.py CLI argument parsing and loop handling."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import chat  # noqa: E402


def test_chat_requires_user_flag():
    with pytest.raises(SystemExit):
        chat.build_parser().parse_args([])


def test_chat_loop_invokes_respond_and_exits(monkeypatch: pytest.MonkeyPatch, capsys):
    inputs = iter(["What is firing?", "quit"])
    seen: list[tuple[str, str, str]] = []

    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    monkeypatch.setattr(
        chat,
        "respond",
        lambda sid, uid, msg: (seen.append((sid, uid, msg)) or "ALT-7811 is firing."),
    )
    rc = chat.main(["--user", "e1071", "--session", "test-chat"])
    assert rc == 0
    assert seen == [("test-chat", "E1071", "What is firing?")]
    out = capsys.readouterr().out
    assert "ALT-7811 is firing." in out
