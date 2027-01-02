"""SOUL.md sections between ``<!-- chat-only -->`` and ``<!-- /chat-only -->`` reach every session except
the dispatcher-owned Kanban worker, and the marker lines reach nobody."""

import logging

import pytest

from agent.delegation_context import non_dispatcher_owned_context
from agent.prompt_builder import build_context_files_prompt, load_soul_md

MARKED = """# Me

Be kind.

<!-- chat-only -->
## Voice

First line = next action.
<!-- /chat-only -->

## Tests

<!-- chat-only -->
- Ask before you act.
<!-- /chat-only -->
- Fix root causes.
"""
FULL = """# Me

Be kind.

## Voice

First line = next action.

## Tests

- Ask before you act.
- Fix root causes."""
WORKER = """# Me

Be kind.

## Tests

- Fix root causes."""


@pytest.fixture
def soul(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    return home / "SOUL.md"


def test_chat_session_keeps_marked_sections_without_the_marker_lines(soul):
    soul.write_text(MARKED, encoding="utf-8")
    assert load_soul_md() == FULL


def test_kanban_worker_drops_marked_sections(soul, monkeypatch):
    soul.write_text(MARKED, encoding="utf-8")
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_test")
    assert load_soul_md() == WORKER
    assert load_soul_md() == WORKER  # a rebuild after compaction keeps the cached prefix
    # A cron run inside the worker process inherits the variable but does not own the task.
    with non_dispatcher_owned_context():
        assert load_soul_md() == FULL


def test_fully_marked_soul_does_not_return_as_a_context_file(soul, monkeypatch, tmp_path):
    """With no identity left, the prompt loads SOUL.md again through the context-files path."""
    soul.write_text("<!-- chat-only -->\nBe chatty.\n<!-- /chat-only -->\n", encoding="utf-8")
    assert "Be chatty." in build_context_files_prompt(cwd=str(tmp_path))
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_test")
    assert load_soul_md() is None
    assert "Be chatty." not in build_context_files_prompt(cwd=str(tmp_path))


@pytest.mark.parametrize("lost", ["<!-- chat-only -->\n", "<!-- /chat-only -->\n"])
def test_marker_without_its_partner_keeps_everything_and_warns(soul, monkeypatch, caplog, lost):
    soul.write_text(MARKED.replace(lost, "", 1), encoding="utf-8")
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_test")
    with caplog.at_level(logging.WARNING, logger="agent.soul_sections"):
        assert load_soul_md() == FULL
    assert "chat-only" in caplog.text
