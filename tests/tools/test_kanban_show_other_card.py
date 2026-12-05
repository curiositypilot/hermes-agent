"""kanban_show of a card that is not the caller's own returns a capped summary;
the caller's own card and ``raw=true`` keep the full payload."""
from __future__ import annotations

import json

import pytest


@pytest.fixture
def two_cards(monkeypatch, tmp_path):
    """A worker (own card claimed) and a busy sibling card with a long history."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_PROFILE", "test-worker")
    monkeypatch.delenv("HERMES_SESSION_ID", raising=False)
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    conn = kbc.connect()
    try:
        own = kb.create_task(conn, title="own card", assignee="test-worker", body="own body")
        kb.claim_task(conn, own)
        own_run = kb._current_run_id(conn, own)
        other = kb.create_task(conn, title="other card", assignee="peer", body="GOAL-LINE\n" + "b" * 9000)
        for attempt in range(4):
            kb.claim_task(conn, other)
            with kb.write_txn(conn):
                kb._end_run(conn, other, outcome="crashed", summary=f"attempt-{attempt} summary " + "s" * 3000,
                            metadata={"attempt": attempt}, error=f"attempt-{attempt} error")
                conn.execute("UPDATE tasks SET status = 'ready', claim_lock = NULL WHERE id = ?", (other,))
        with kb.write_txn(conn):
            for _ in range(200):
                kb._append_event(conn, other, "heartbeat")
        for i in range(12):
            kb.add_comment(conn, other, author="w", body=f"comment-{i} " + "c" * 2000)
    finally:
        conn.close()
    monkeypatch.setenv("HERMES_KANBAN_TASK", own)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(own_run))
    return own, other


def _show(args):
    from tools import kanban_tools as kt
    out = kt._handle_show(args)
    return out, json.loads(out)


def test_other_card_show_is_capped_summary(two_cards):
    _own, other = two_cards
    out, d = _show({"task_id": other})
    assert len(out) <= 6000
    assert not {"events", "runs", "comments", "worker_context", "heartbeats"} & d.keys()
    assert "raw=true" in d["summary_note"]
    card = d["card"]
    assert "other card" in card and "GOAL-LINE" in card
    assert "attempt-3 summary" in card and '"attempt": 3' in card  # latest handoff + metadata
    assert "attempt-2" not in card  # earlier attempts collapsed
    assert "comment-11" in card and "comment-7" in card and "comment-6" not in card  # last 5 comments only
    assert d["task"]["id"] == other and "body" not in d["task"]


def test_own_card_and_raw_keep_full_payload(two_cards):
    own, other = two_cards
    _, mine = _show({})
    assert mine["task"]["id"] == own
    assert {"worker_context", "runs", "comments"} <= mine.keys() and "card" not in mine
    _, raw = _show({"task_id": other, "raw": True})
    assert {"events", "runs", "comments", "worker_context"} <= raw.keys() and "card" not in raw
    assert len(raw["runs"]) == 4 and len(raw["comments"]) == 12
