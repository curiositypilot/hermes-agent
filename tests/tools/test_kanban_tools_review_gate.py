"""kanban_request_changes loads only on a worker run claimed from review (the one run it can
succeed on); interactive profiles with the kanban toolset keep it."""
from pathlib import Path

import pytest


@pytest.fixture
def board(monkeypatch, tmp_path):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_PROFILE", "builder")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    from agent import delegation_context
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    monkeypatch.setattr(delegation_context, "_REVIEW_RUN_MEMO", {})
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    conn = kbc.connect()
    yield kb, conn
    conn.close()


def _bind(monkeypatch, task_id: str, run_id: int) -> None:
    monkeypatch.setenv("HERMES_KANBAN_TASK", task_id)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run_id))


def _gate() -> bool:
    from tools.kanban_tools import _check_kanban_review_mode
    return _check_kanban_review_mode()


def test_request_changes_only_on_review_run(board, monkeypatch):
    kb, conn = board
    tid = kb.create_task(conn, title="t", assignee="builder")
    implementation = kb.claim_task(conn, tid, claimer="builder:1")
    _bind(monkeypatch, tid, implementation.current_run_id)
    assert _gate() is False

    assert kb.request_review(conn, tid, reviewer="builder", summary="ready",
                             expected_run_id=implementation.current_run_id)
    review = kb.claim_review_task(conn, tid, claimer="builder:2")
    _bind(monkeypatch, tid, review.current_run_id)
    assert _gate() is True
    # The same run reaches the tool through the real schema assembly.
    from model_tools import get_tool_definitions
    names = {td["function"]["name"] for td in get_tool_definitions(
        enabled_toolsets=["kanban"], skip_tool_search_assembly=True)}
    assert "kanban_request_changes" in names


def test_unreadable_claim_keeps_tool(board, monkeypatch, caplog):
    def broken():
        raise OSError("board gone")
    monkeypatch.setattr("agent.delegation_context.owned_kanban_review_run", broken)
    _bind(monkeypatch, "t_x", 1)
    with caplog.at_level("WARNING", logger="tools.kanban_tools"):
        assert _gate() is True
    assert any("kanban_request_changes kept" in r.message for r in caplog.records)


def test_non_worker_contexts_match_lifecycle_gate(board, monkeypatch):
    from tools.kanban_tools import _check_kanban_mode
    called = []
    monkeypatch.setattr("agent.delegation_context.owned_kanban_review_run",
                        lambda: called.append(1) or False)
    # Interactive profile, no task env: the profile toolset decides, as for every lifecycle tool.
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    assert _gate() == _check_kanban_mode()
    # A delegate child inherits the env without owning the task: hidden like the other tools.
    _bind(monkeypatch, "t_x", 1)
    from agent.delegation_context import delegated_child_context
    with delegated_child_context():
        assert _gate() is False and _check_kanban_mode() is False
    assert not called
