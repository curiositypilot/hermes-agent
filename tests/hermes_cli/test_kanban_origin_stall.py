"""Origin stall detector: one ``origin_stalled`` event per stall episode of a chat-started card.

Fixtures replay real board rows (times UTC): t_dd6b8279 sat ready from 12-03 15:59 under a
``quota_hold`` streak until 12-04 11:48; t_6c15ccc8 was claimed 12-04 16:18 and only
auto-heartbeated (no note) until its next comment at 17:58. t_ea058478 and t_37766659 waited behind
the in-flight cap on 12-21 and were wrongly reported as stalled.
"""

import calendar
import json
import time

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_db_notify as kbn
from hermes_cli.kanban_db_dispatch_holds import _last_streak_event
from hermes_cli.kanban_db_origin_stall import detect_origin_stalls
from hermes_cli.kanban_routing import QuotaVerdict, is_queue_hold

MIN = 60
ON = {"kanban": {"origin_push": {"enabled": True}}}


def _utc(stamp: str) -> int:
    return calendar.timegm(time.strptime(stamp, "%Y-%m-%d %H:%M" + (":%S" if stamp.count(":") == 2 else "")))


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
        "reason": "quota_hold", "note": "anthropic quota mode tight needs P2 (card P1)", "lane": "ready"})

    assert detect_origin_stalls(conn, now=ready + 29 * MIN, cfg=ON) == []
    assert detect_origin_stalls(conn, now=ready + 30 * MIN, cfg=ON) == [(tid, "ready")]
    (stall,) = _stalls(conn, tid)
    assert stall["stall"] == "ready" and stall["since"] == ready and stall["minutes"] == 30
    assert stall["hold"].startswith("quota_hold")
    assert detect_origin_stalls(conn, now=ready + 20 * 3600, cfg=ON) == []
    assert len(_stalls(conn, tid)) == 1, "one event per episode, however long the hold lasts"
    kind, payload = _last_streak_event(conn, tid)
    assert kind == "routing_held" and payload["reason"] == "quota_hold", "a stall must not end the hold streak"


def _held(conn, tid, at, note):
    _event(conn, tid, "routing_held", at, {"reason": "quota_hold", "note": note, "lane": "ready"})


def test_ready_stall_carries_the_lift_time_of_its_newest_hold(tmp_path, monkeypatch):
    conn = _conn(tmp_path, monkeypatch)
    ready, lifts = _utc("2026-12-21 22:04:00"), _utc("2026-12-26 04:00")
    note = "anthropic quota mode closed needs P4 (card P2)"
    known, unknown = _card(conn, ready), _card(conn, ready)
    for tid, last in ((known, {"retry_at": lifts}), (unknown, {})):
        _event(conn, tid, "routing_held", ready + 30, {
            "reason": "quota_hold", "note": note, "retry_at": _utc("2026-12-22 00:50")})
        _event(conn, tid, "routing_held", ready + 60, {"reason": "quota_hold", "note": note, **last})
    assert len(detect_origin_stalls(conn, now=ready + 30 * MIN, cfg=ON)) == 2
    assert _stalls(conn, known)[0]["retry_at"] == lifts
    assert "retry_at" not in _stalls(conn, unknown)[0]
    assert {s["hold"] for tid in (known, unknown) for s in _stalls(conn, tid)} == {f"quota_hold: {note}"}


def test_card_queued_behind_the_inflight_cap_is_not_stalled(tmp_path, monkeypatch):
    """Replay of t_ea058478: capped from the first tick, claimed after 199 minutes."""
    conn = _conn(tmp_path, monkeypatch)
    ready = _utc("2026-12-21 11:20")
    tid = _card(conn, ready)
    _held(conn, tid, ready + 30, "in-flight cap anthropic 4/4 (card P2)")
    assert detect_origin_stalls(conn, now=ready + 30 * MIN, cfg=ON) == []
    assert detect_origin_stalls(conn, now=ready + 199 * MIN, cfg=ON) == []


def test_ready_clock_starts_at_the_budget_hold_that_follows_queueing(tmp_path, monkeypatch):
    """Replay of t_37766659."""
    conn = _conn(tmp_path, monkeypatch)
    ready = _utc("2026-12-21 21:09:44")
    tid = _card(conn, ready)
    _held(conn, tid, _utc("2026-12-21 21:10:45"), "anthropic quota mode closed needs P4 (card P2)")
    _held(conn, tid, _utc("2026-12-21 21:19:55"), "in-flight cap anthropic 8/8 (card P2)")
    assert detect_origin_stalls(conn, now=_utc("2026-12-21 21:40:21"), cfg=ON) == []
    _held(conn, tid, _utc("2026-12-21 21:50:34"), "anthropic quota mode closed needs P4 (card P2)")
    assert detect_origin_stalls(conn, now=_utc("2026-12-21 22:20:33"), cfg=ON) == []
    assert detect_origin_stalls(conn, now=_utc("2026-12-21 22:20:34"), cfg=ON) == [(tid, "ready")]
    (stall,) = _stalls(conn, tid)
    assert "quota mode closed" in stall["hold"] and stall["since"] == ready and stall["minutes"] == 70


@pytest.mark.parametrize("extra, limit", [({}, 720), ({"stall_queued_minutes": 60}, 60)])
@pytest.mark.parametrize("flipping", [False, True])
def test_a_card_starved_behind_the_cap_stalls_at_the_safety_net(tmp_path, monkeypatch, extra, limit, flipping):
    conn = _conn(tmp_path, monkeypatch)
    ready = _utc("2026-12-21 08:00")
    tid = _card(conn, ready)
    notes = ["in-flight cap anthropic 4/4 (card P2)", "anthropic quota mode closed needs P4 (card P2)"]
    for i in range(limit // 20 if flipping else 1):
        _held(conn, tid, ready + 30 + i * 20 * MIN, notes[i % 2])
    cfg = {"kanban": {"origin_push": {"enabled": True, **extra}}}
    assert detect_origin_stalls(conn, now=ready + (limit - 1) * MIN, cfg=cfg) == []
    assert detect_origin_stalls(conn, now=ready + limit * MIN, cfg=cfg) == [(tid, "ready")]


def test_respawn_guard_after_queueing_starts_the_clock_and_is_the_named_hold(tmp_path, monkeypatch):
    conn = _conn(tmp_path, monkeypatch)
    ready = _utc("2026-12-21 08:00")
    tid = _card(conn, ready)
    _held(conn, tid, ready + 30, "in-flight cap anthropic 4/4 (card P2)")
    guard = ready + 45 * MIN
    _event(conn, tid, "respawn_guarded", guard, {"reason": "active_pr"})
    assert detect_origin_stalls(conn, now=guard + 29 * MIN, cfg=ON) == []
    assert detect_origin_stalls(conn, now=guard + 30 * MIN, cfg=ON) == [(tid, "ready")]
    assert _stalls(conn, tid)[0]["hold"] == "active_pr"


@pytest.mark.parametrize("queued_first", [False, True])
def test_a_second_budget_hold_does_not_restart_the_clock(tmp_path, monkeypatch, queued_first):
    conn = _conn(tmp_path, monkeypatch)
    ready = clock = _utc("2026-12-21 08:00")
    tid = _card(conn, ready)
    if queued_first:
        _held(conn, tid, ready + 30, "in-flight cap anthropic 4/4 (card P2)")
        clock = ready + 40 * MIN
    _held(conn, tid, clock, "anthropic quota mode tight needs P3 (card P2)")
    _held(conn, tid, clock + 20 * MIN, "anthropic quota mode closed needs P4 (card P2)")
    assert detect_origin_stalls(conn, now=clock + 29 * MIN, cfg=ON) == []
    assert detect_origin_stalls(conn, now=clock + 30 * MIN, cfg=ON) == [(tid, "ready")]


@pytest.mark.parametrize("reason, note, queued", [
    ("quota_hold", "in-flight cap anthropic 4/4 (card P0, gate P1 via t_4ea80d98)", True),
    ("quota_hold", "xai headroom 3% < 10% needs P3; in-flight cap anthropic 8/8 (card P2)", True),
    ("quota_hold", QuotaVerdict("anthropic", 0.0, 0.0, 0, kind="inflight", cap=(4, 4)).describe(), True),
    ("quota_hold", "anthropic quota mode closed needs P4 (card P2)", False),
    ("quota_hold", "pinned candidate unavailable", False),
    ("quota_hold", "no in-flight cap hit", False),
    ("quota_hold", "", False),
    ("quota_hold", None, False),
    ("tier_exhausted", "in-flight cap anthropic 4/4 (card P2)", False),
])
def test_is_queue_hold(reason, note, queued):
    payload = {"reason": reason} if note is None else {"reason": reason, "note": note}
    assert is_queue_hold(payload) is queued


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
