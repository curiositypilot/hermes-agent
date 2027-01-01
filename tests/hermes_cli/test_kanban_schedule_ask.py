"""``then=ask``: a dated card that comes due goes to the user, never to a worker."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd

PAST, FUTURE = "2020-01-02T09:00:00+00:00", "2999-01-01T00:00:00+00:00"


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


def _tick(conn):
    seen: list[str] = []
    kbd.dispatch_once(conn, spawn_fn=lambda task, _ws, board=None: seen.append(task.id) or 4242)
    return seen


@pytest.mark.parametrize("then,status,started", [("ask", "blocked", False), ("start", "running", True),
                                                 (None, "running", True)])
def test_due_card_follows_its_mode(conn, all_assignees_spawnable, then, status, started):
    parked = kb.create_task(conn, title="parked", assignee="w")
    assert kb.schedule_task(conn, parked, reason="call the bank", until=PAST, then=then)
    created = kb.create_task(conn, title="created", assignee="w", scheduled_until=PAST, scheduled_then=then)
    assert kb.get_task(conn, created).status == "scheduled"

    assert set(_tick(conn)) == ({parked, created} if started else set())
    for tid in (parked, created):
        task = kb.get_task(conn, tid)
        assert (task.status, task.scheduled_until, task.scheduled_then) == (status, None, None)
    if then == "ask":
        assert kb.get_task(conn, parked).block_kind == "needs_input"
        event = [e for e in kb.list_events(conn, parked) if e.kind == "blocked"][-1]
        assert event.payload["kind"] == "needs_input" and "call the bank" in event.payload["reason"]
        assert _tick(conn) == []  # stays with the user on later ticks
        assert kb.unblock_task(conn, parked) and _tick(conn) == [parked]


def test_ask_waits_for_its_date_and_its_parents(conn, all_assignees_spawnable):
    parent = kb.create_task(conn, title="parent")
    child = kb.create_task(conn, title="child", assignee="w", parents=[parent],
                           scheduled_until=PAST, scheduled_then="ask")
    later = kb.create_task(conn, title="later", assignee="w", scheduled_until=FUTURE, scheduled_then="ask")
    assert _tick(conn) == []
    assert [kb.get_task(conn, t).status for t in (child, later)] == ["scheduled", "scheduled"]
    kb.complete_task(conn, parent, result="done")
    assert _tick(conn) == []
    assert [kb.get_task(conn, t).status for t in (child, later)] == ["blocked", "scheduled"]


@pytest.mark.parametrize("kwargs", [
    {"scheduled_then": "ask"}, {"scheduled_until": FUTURE, "scheduled_then": "later"},
    {"scheduled_until": "soon"}, {"scheduled_until": FUTURE, "triage": True},
])
def test_bad_dates_create_nothing(conn, kwargs):
    with pytest.raises(ValueError):
        kb.create_task(conn, title="x", **kwargs)
    assert conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 0


def test_repark_without_mode_drops_the_old_one(conn):
    tid = kb.create_task(conn, title="x", assignee="w", scheduled_until=FUTURE, scheduled_then="ask")
    kb.unblock_task(conn, tid)
    assert kb.schedule_task(conn, tid, until=FUTURE)
    assert kb.get_task(conn, tid).scheduled_then is None


def test_worker_tools_take_the_card_fields(conn, monkeypatch):
    import json

    from tools import kanban_tools as kt

    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    made = json.loads(kt._handle_create({"title": "t", "assignee": "w", "complexity": "l", "until": FUTURE,
                                         "then": "ask"}))
    task = kb.get_task(conn, made["task_id"])
    assert (task.complexity, task.status, task.scheduled_then) == ("L", "scheduled", "ask")
    other = kb.create_task(conn, title="o", assignee="w")
    kt._handle_schedule({"task_id": other, "reason": "wait", "until": FUTURE, "then": "ask"})
    assert kb.get_task(conn, other).scheduled_then == "ask"
