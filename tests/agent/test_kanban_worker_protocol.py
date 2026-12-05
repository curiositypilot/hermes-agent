"""The fork's Kanban worker protocol is composed per run type from the owned task's board state."""

from __future__ import annotations

import logging

import pytest

from agent import kanban_worker_protocol as kwp
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc

IMPLEMENTER_FINISH = "Work done → `kanban_complete`"
CHILDREN_RULE = "your implementation phase is done"
REVIEW_HEADER = "## Review run"
ORCHESTRATOR_RULES = ("## Orchestrator mode", "**Decision ownership.**", "BOTH card bodies",
                      "workers cannot see sibling context")


@pytest.fixture
def board(monkeypatch, tmp_path):
    path = tmp_path / "kanban.db"
    monkeypatch.setenv("HERMES_KANBAN_DB", str(path))
    kb._INITIALIZED_PATHS.clear()
    conn = kbc.connect(path)
    try:
        yield conn
    finally:
        conn.close()


def _claimed(conn, **kwargs):
    task_id = kb.create_task(conn, title=kwargs.pop("title", "Fix the exporter"), assignee="builder", **kwargs)
    assert kb.claim_task(conn, task_id, claimer="builder:1") is not None
    return task_id


def test_plain_card_gets_the_implementer_finish_only(board):
    guidance = kwp.worker_guidance(_claimed(board))

    assert IMPLEMENTER_FINISH in guidance and "`kanban_request_review`" in guidance
    for absent in (REVIEW_HEADER, CHILDREN_RULE, "git worktree add", *ORCHESTRATOR_RULES):
        assert absent not in guidance, absent


def test_card_with_a_review_child_is_told_to_complete(board):
    task_id = _claimed(board)
    kb.create_task(board, title="QA: exporter", assignee="reviewer", parents=[task_id])

    guidance = kwp.worker_guidance(task_id)

    assert CHILDREN_RULE in guidance and "sticky-block" in guidance
    assert REVIEW_HEADER not in guidance


def test_run_claimed_from_review_column_gets_reviewer_verdicts_not_implementer_finish(board):
    task_id = _claimed(board)
    kb.create_task(board, title="follow-up", assignee="builder", parents=[task_id])
    implementation = kb.get_task(board, task_id)
    assert kb.request_review(board, task_id, summary="ready", expected_run_id=implementation.current_run_id)
    assert kb.claim_review_task(board, task_id, claimer="reviewer:1") is not None

    guidance = kwp.worker_guidance(task_id)

    assert REVIEW_HEADER in guidance and "`kanban_request_changes`" in guidance
    assert IMPLEMENTER_FINISH not in guidance and CHILDREN_RULE not in guidance


@pytest.mark.parametrize("kwargs", [
    {"title": "Orchestrate: page readability rules"},
    {"title": "Movis GTM research: full run (orchestrator)"},
    {"skills": ["kanban-orchestrator"]},
])
def test_decomposition_card_gets_orchestrator_mode(board, kwargs):
    guidance = kwp.worker_guidance(_claimed(board, **kwargs))

    for rule in ORCHESTRATOR_RULES:
        assert rule in guidance, rule


def test_worktree_card_gets_the_worktree_recipe(board, tmp_path):
    task_id = _claimed(board, workspace_kind="worktree", workspace_path=str(tmp_path / "wt"))

    assert "git worktree add" in kwp.worker_guidance(task_id)


def test_unreadable_task_logs_and_keeps_every_implementer_rule(board, caplog):
    with caplog.at_level(logging.WARNING, logger=kwp.__name__):
        guidance = kwp.worker_guidance("t_missing")

    assert "t_missing" in caplog.text and "LookupError" in caplog.text
    for rule in (IMPLEMENTER_FINISH, CHILDREN_RULE, "git worktree add", *ORCHESTRATOR_RULES):
        assert rule in guidance, rule
    assert REVIEW_HEADER not in guidance


@pytest.mark.parametrize("shape", [
    kwp.RunShape(), kwp.RunShape(review=True), kwp.RunShape(children=True, worktree=True),
    kwp.RunShape(orchestrator=True),
])
def test_every_run_type_keeps_the_rules_no_other_text_carries(shape):
    """The core rules reach every worker: card-first orientation with the re-read cases, the
    run-scope reaper and its escape (t_1af94ae5), headless block-not-clarify, the done-card
    hand-off (t_178afeba) and the CLI ban."""
    guidance = kwp.compose(shape)

    assert "first message is the card" in guidance and "`kanban_show()` first" not in guidance
    for marker in ("compaction", "[truncated", "earlier comments omitted", "(+N more)",
                   "systemd-run --user", "persist_on_release",
                   "so the task surfaces on the board as needing input",
                   "Never complete a task you didn't finish", "`hermes kanban <verb>`"):
        assert marker in guidance, marker
    bullet = next(ln for ln in guidance.splitlines() if ln.startswith("- **Comments**"))
    assert "done or" in bullet and "archived card never spawns" in bullet and "kanban_create" in bullet
