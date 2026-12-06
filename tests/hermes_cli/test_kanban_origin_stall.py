"""Origin stall detector: one ``origin_stalled`` event per stall episode of a chat-started card.

Fixtures replay real board rows (times UTC): t_dd6b8279 sat ready from 12-03 15:59 under a
``quota_hold`` streak until 12-04 11:48; t_6c15ccc8 was claimed 12-04 16:18 and only
auto-heartbeated (no note) until its next comment at 17:58.
"""

import calendar
import json
import time

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_db_notify as kbn
from hermes_cli.kanban_db_dispatch_holds import _last_streak_event
from hermes_cli.kanban_db_origin_stall import detect_origin_stalls

MIN = 60
ON = {"kanban": {"origin_push": {"enabled": True}}}


def _utc(stamp: str) -> int:
    return calendar.timegm(time.strptime(stamp, "%Y-%m-%d %H:%M"))


def _conn(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "stall.db"))
    kb.init_db()
    return kbc.connect()


def _event(conn, tid, kind, at, payload=None, run_id=None):
    with kb.write_txn(conn):
        kb._append_event(conn, tid, kind, payload, run_id=run_id)
        conn.execute("UPDATE task_events SET created_at = ? WHERE id = "
                     "(SELECT MAX(id) FROM task_events WHERE task_id = ?)", (at, tid))


def _card(conn, ready_at, mode: "str | None" = "origin", title="Chat card"):
    """A ready card whose only ready event is its ``created`` row, stamped *ready_at*."""
    tid = kb.create_task(conn, title=title, assignee="worker")
    if mode:
        kbn.add_notify_sub(conn, task_id=tid, platform="telegram", chat_id="chat-1", chat_type="dm",
                           delivery_mode=mode, delivery_metadata={"origin_batch": "msg-1"})
    with kb.write_txn(conn):
        conn.execute("UPDATE task_events SET created_at = ? WHERE task_id = ?", (ready_at, tid))
        conn.execute("UPDATE tasks SET created_at = ? WHERE id = ?", (ready_at, tid))
    return tid


def _claim(conn, tid, started_at):
    task = kb.claim_task(conn, tid)
    assert task is not None
    with kb.write_txn(conn):
        conn.execute("UPDATE task_runs SET started_at = ? WHERE id = ?", (started_at, task.current_run_id))
    return task.current_run_id


def _stalls(conn, tid):
    rows = conn.execute("SELECT payload, run_id FROM task_events WHERE task_id = ? AND kind = 'origin_stalled' "
                        "ORDER BY id", (tid,)).fetchall()
    return [json.loads(r["payload"]) for r in rows]


def _autobeats(conn, tid, run_id, start, end):
    for at in range(start, end + 1, MIN):
        _event(conn, tid, "heartbeat", at, None, run_id=run_id)


def test_quota_held_ready_card_stalls_once_and_keeps_its_hold_streak(tmp_path, monkeypatch):
    conn = _conn(tmp_path, monkeypatch)
    ready = _utc("2026-12-03 15:59")
    tid = _card(conn, ready)
    _event(conn, tid, "routing_held", ready + 30, {
        "reason": "quota_hold", "note": "in-flight cap anthropic 4/4 (card P2)", "lane": "ready"})

    assert detect_origin_stalls(conn, now=ready + 29 * MIN, cfg=ON) == []
    assert detect_origin_stalls(conn, now=ready + 30 * MIN, cfg=ON) == [(tid, "ready")]
    (stall,) = _stalls(conn, tid)
    assert stall["stall"] == "ready" and stall["since"] == ready and stall["minutes"] == 30
    assert stall["hold"].startswith("quota_hold")
    assert detect_origin_stalls(conn, now=ready + 20 * 3600, cfg=ON) == []
    assert len(_stalls(conn, tid)) == 1, "one event per episode, however long the hold lasts"
    kind, payload = _last_streak_event(conn, tid)
    assert kind == "routing_held" and payload["reason"] == "quota_hold", "a stall must not end the hold streak"


def test_quiet_run_stalls_at_one_hour_and_bare_heartbeats_are_not_progress(tmp_path, monkeypatch):
    conn = _conn(tmp_path, monkeypatch)
    claimed = _utc("2026-12-04 16:18")
    tid = _card(conn, claimed - 5 * MIN)
    run_id = _claim(conn, tid, claimed)
    _autobeats(conn, tid, run_id, claimed + MIN, claimed + 60 * MIN)

    assert detect_origin_stalls(conn, now=claimed + 59 * MIN, cfg=ON) == []
    assert detect_origin_stalls(conn, now=claimed + 60 * MIN, cfg=ON) == [(tid, "running")]
    (stall,) = _stalls(conn, tid)
    assert stall["run_id"] == run_id and stall["quiet_minutes"] == 60 and stall["last_note"] is None


def _progress_moves_stall(tmp_path, monkeypatch, add_progress):
    conn = _conn(tmp_path, monkeypatch)
    claimed = _utc("2026-12-04 16:18")
    tid = _card(conn, claimed - 5 * MIN)
    run_id = _claim(conn, tid, claimed)
    _autobeats(conn, tid, run_id, claimed + MIN, claimed + 75 * MIN)
    add_progress(conn, tid, run_id, _utc("2026-12-04 17:00"))
    assert detect_origin_stalls(conn, now=_utc("2026-12-04 17:18"), cfg=ON) == []
    assert detect_origin_stalls(conn, now=_utc("2026-12-04 17:29"), cfg=ON) == []
    assert detect_origin_stalls(conn, now=_utc("2026-12-04 17:30"), cfg=ON) == [(tid, "running")]
    return _stalls(conn, tid)[0]


def test_noted_heartbeat_moves_the_running_stall(tmp_path, monkeypatch):
    stall = _progress_moves_stall(tmp_path, monkeypatch, lambda conn, tid, run_id, at: _event(
        conn, tid, "heartbeat", at, {"note": "tests written, running the suite"}, run_id=run_id))
    assert stall["quiet_minutes"] == 30 and stall["last_note"] == "tests written, running the suite"


def test_comment_moves_the_running_stall(tmp_path, monkeypatch):
    def comment(conn, tid, run_id, at):
        kb.add_comment(conn, tid, "worker", "found the root cause")
        with kb.write_txn(conn):
            conn.execute("UPDATE task_comments SET created_at = ? WHERE task_id = ?", (at, tid))
    stall = _progress_moves_stall(tmp_path, monkeypatch, comment)
    assert stall["last_note"] == "found the root cause"


def test_new_run_and_re_ready_are_new_episodes(tmp_path, monkeypatch):
    conn = _conn(tmp_path, monkeypatch)
    t0 = _utc("2026-12-04 08:00")
    tid = _card(conn, t0)
    assert detect_origin_stalls(conn, now=t0 + 31 * MIN, cfg=ON) == [(tid, "ready")]

    first_run = _claim(conn, tid, t0 + 40 * MIN)
    assert detect_origin_stalls(conn, now=t0 + 101 * MIN, cfg=ON) == [(tid, "running")]
    assert detect_origin_stalls(conn, now=t0 + 140 * MIN, cfg=ON) == []
    # The worker crashes; the card goes back to ready with no ready-kind event, as a crash does.
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET status = 'ready', claim_lock = NULL, claim_expires = NULL, "
                     "current_run_id = NULL WHERE id = ?", (tid,))
        conn.execute("UPDATE task_runs SET ended_at = ?, status = 'crashed' WHERE id = ?",
                     (t0 + 150 * MIN, first_run))
    assert detect_origin_stalls(conn, now=t0 + 170 * MIN, cfg=ON) == [], "ready clock restarts at the run end"
    assert detect_origin_stalls(conn, now=t0 + 180 * MIN, cfg=ON) == [(tid, "ready")]

    second_run = _claim(conn, tid, t0 + 200 * MIN)
    assert second_run != first_run
    assert detect_origin_stalls(conn, now=t0 + 261 * MIN, cfg=ON) == [(tid, "running")]

    # Blocked, then unblocked: a fresh ready episode.
    assert kb.block_task(conn, tid, reason="needs a key", kind="needs_input")
    assert kb.unblock_task(conn, tid)
    unblocked = conn.execute("SELECT MAX(created_at) AS at FROM task_events WHERE task_id = ? "
                             "AND kind = 'unblocked'", (tid,)).fetchone()["at"]
    task = kb.get_task(conn, tid)
    assert task is not None and task.status == "ready"
    assert detect_origin_stalls(conn, now=unblocked + 31 * MIN, cfg=ON) == [(tid, "ready")]
    assert [s["stall"] for s in _stalls(conn, tid)] == ["ready", "running", "ready", "running", "ready"]


def test_cards_without_an_origin_sub_or_with_origin_push_off_never_stall(tmp_path, monkeypatch):
    conn = _conn(tmp_path, monkeypatch)
    t0 = _utc("2026-12-04 08:00")
    plain = _card(conn, t0, mode=None, title="CLI card")
    notify = _card(conn, t0, mode="notify", title="Notify card")
    child = _card(conn, t0, mode="origin_fail", title="Worker child")
    origin = _card(conn, t0, title="Chat card")
    off = {"kanban": {"origin_push": {"enabled": False}}}
    assert detect_origin_stalls(conn, now=t0 + 2 * 3600, cfg=off) == []
    assert detect_origin_stalls(conn, now=t0 + 2 * 3600, cfg=ON) == [(origin, "ready")]
    for tid in (plain, notify, child):
        assert _stalls(conn, tid) == []


def test_dispatch_tick_writes_stalls_even_when_full_and_never_on_dry_run(tmp_path, monkeypatch):
    conn = _conn(tmp_path, monkeypatch)
    tid = _card(conn, int(time.time()) - 31 * MIN)
    spawned = []

    def spawn(task, workspace, board=None):
        spawned.append(task.id)

    dry = kbd.dispatch_once(conn, spawn_fn=spawn, dry_run=True)
    assert dry.origin_stalled == [] and _stalls(conn, tid) == []

    full = kbd.dispatch_once(conn, spawn_fn=spawn, max_spawn=0)
    assert spawned == [], "max_spawn=0: no slot, the tick returns before spawning"
    assert full.origin_stalled == [(tid, "ready")]
    assert len(_stalls(conn, tid)) == 1
