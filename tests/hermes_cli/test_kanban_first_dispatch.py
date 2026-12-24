"""A PR link in a comment is an input to a card's first run, not proof of duplicate work.

The ``active_pr`` respawn guard protects a PR a worker already opened, so it needs a worker
to have run. Same rule as upstream #137854.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd

PR_LINKS = (
    "Upstream PRs to read first: https://github.com/example/repo/pull/41 "
    "and https://github.com/example/repo/pull/42"
)


@pytest.fixture
def conn(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    c = kbc.connect()
    yield c
    c.close()


def _add_run(conn, tid: str, outcome: Optional[str]) -> None:
    """The card's only run, an hour ago; ``None`` = started and never finished."""
    started = int(time.time()) - 3600
    with kb.write_txn(conn):
        conn.execute(
            "INSERT INTO task_runs (task_id, profile, status, outcome, started_at, ended_at) VALUES (?, 'default', ?, ?, ?, ?)",
            (tid, outcome or "running", outcome, started, started + 60 if outcome else None),
        )


def test_first_dispatch_ignores_pr_links_in_comments(conn) -> None:
    """Replays t_0adce66f: created ready, the filer (same profile as the assignee)
    links PRs 36 s later, the dispatcher ticks 35 s after that. No run exists."""
    tid = kb.create_task(conn, title="review the intake", assignee="default")
    kb.add_comment(conn, tid, author="default", body=PR_LINKS)
    now = int(time.time())
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET created_at = ? WHERE id = ?", (now - 71, tid))
        conn.execute("UPDATE task_comments SET created_at = ? WHERE task_id = ?", (now - 35, tid))
    assert not kb.list_runs(conn, tid)

    assert kbd.check_respawn_guard(conn, tid) is None
    result = kbd.dispatch_once(conn, dry_run=True)
    assert tid in [row[0] for row in result.spawned]
    assert tid not in dict(result.respawn_guarded)


@pytest.mark.parametrize(
    ("runs", "expected"),
    [
        pytest.param([], None, id="no-run"),
        pytest.param(["spawn_failed"], None, id="spawn_failed"),
        pytest.param(["crashed"], "active_pr", id="crashed"),
        pytest.param(["reclaimed"], "active_pr", id="reclaimed"),
        pytest.param(["timed_out"], "active_pr", id="timed_out"),
        pytest.param([None], "active_pr", id="unfinished"),
    ],
)
def test_pr_comment_guards_only_after_a_worker_ran(conn, runs, expected) -> None:
    tid = kb.create_task(conn, title="implement", assignee="default")
    for outcome in runs:
        _add_run(conn, tid, outcome)
    kb.add_comment(conn, tid, author="default", body=PR_LINKS)

    assert kbd.check_respawn_guard(conn, tid) == expected
