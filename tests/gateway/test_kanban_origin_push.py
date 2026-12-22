"""Origin push: batch status wakes for cards a chat created (delivery_mode origin/origin_fail).

Driven through the real notifier tick (``GatewayRunner._kanban_notifier_watcher``) against a temp
board; timestamps are rewritten to the recorded times of real batches so the replay decides
exactly as the live notifier would have.
"""

import asyncio
import calendar
import time

from gateway.config import Platform
from gateway.run import GatewayRunner
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_notify as kbn
from hermes_cli.kanban_db_origin_stall import detect_origin_stalls

CHAT = "chat-1"


class RefusingAdapter:
    """Push-capable adapter whose turn queue never admits the wake."""

    def __init__(self):
        self.sent = []
        self.handled = []

    async def send(self, chat_id, text, metadata=None):
        self.sent.append(text)

    async def handle_message(self, event):
        self.handled.append(event)


class RecordingAdapter:
    """Push-capable adapter: ``send`` is the passive ping, ``handle_message`` the wake."""

    def __init__(self):
        self.sent = []
        self.handled = []

    async def send(self, chat_id, text, metadata=None):
        self.sent.append(text)

    async def handle_message(self, event):
        self.handled.append(event)
        event._gateway_accepted = True


def _utc(stamp: str) -> int:
    return calendar.timegm(time.strptime(stamp, "%Y-%m-%d %H:%M:%S"))


def _tick(monkeypatch, adapter):
    runner = GatewayRunner.__new__(GatewayRunner)
    runner._running = True
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner._kanban_sub_fail_counts = {}
    runner._kanban_dispatcher_lock_handle = object()
    real_sleep = asyncio.sleep

    async def fake_sleep(delay):
        if delay == 5:
            return
        runner._running = False
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    asyncio.run(runner._kanban_notifier_watcher(interval=1))
    monkeypatch.setattr(asyncio, "sleep", real_sleep)


def _board(tmp_path, monkeypatch, name="origin.db"):
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / name))
    kb.init_db()


def _set_time(conn, tid, created_at):
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET created_at = ? WHERE id = ?", (created_at, tid))
        conn.execute("UPDATE kanban_notify_subs SET created_at = ? WHERE task_id = ?", (created_at, tid))


def _stamp_last_event(conn, tid, at):
    with kb.write_txn(conn):
        conn.execute(
            "UPDATE task_events SET created_at = ? WHERE id = "
            "(SELECT MAX(id) FROM task_events WHERE task_id = ?)", (at, tid))


def _origin_card(conn, title, created_at, batch="msg-1", parents=()):
    tid = kb.create_task(conn, title=title, assignee="worker", parents=list(parents),
                         session_id="agent:main:telegram:dm:chat-1")
    kbn.add_notify_sub(conn, task_id=tid, platform="telegram", chat_id=CHAT, chat_type="dm",
                       delivery_mode="origin", delivery_metadata={"origin_batch": batch})
    _set_time(conn, tid, created_at)
    return tid


def _complete(conn, tid, at, summary="done"):
    assert kb.complete_task(conn, tid, summary=summary, force=True)
    _stamp_last_event(conn, tid, at)


def _replay(tmp_path, monkeypatch, cards):
    """cards: [(title, created, completed)]; one tick per completion, in completion order."""
    _board(tmp_path, monkeypatch)
    adapter = RecordingAdapter()
    conn = kbc.connect()
    try:
        ids = {title: _origin_card(conn, title, _utc(created)) for title, created, _ in cards}
        wakes = []
        for title, _, completed in sorted(cards, key=lambda c: c[2]):
            before = len(adapter.handled)
            _complete(conn, ids[title], _utc(completed), summary=f"{title} handoff\nsecond line")
            _tick(monkeypatch, adapter)
            if len(adapter.handled) > before:
                wakes.append(completed)
    finally:
        conn.close()
    return adapter, wakes, ids


MERGE_1203 = [  # MB's 3 Dec project-merge batch: six chat cards, recorded times (UTC).
    ("Project merge", "2026-12-03 10:34:34", "2026-12-03 11:16:00"),
    ("QA: project merge", "2026-12-03 10:34:37", "2026-12-03 11:21:07"),
    ("Sort the untagged memories", "2026-12-03 10:34:41", "2026-12-03 12:07:31"),
    ("QA: untagged-memory sort", "2026-12-03 10:34:45", "2026-12-03 12:12:20"),
    ("Tag-cleanup pass", "2026-12-03 10:34:48", "2026-12-03 12:42:44"),
    ("QA: tag-cleanup pass", "2026-12-03 10:34:51", "2026-12-03 12:50:48"),
]

PITCH_1128 = [  # 28 Nov batch: five ground-verify cards and their QA cards.
    ("Ground-verify: pitch script", "2026-11-28 15:54:20", "2026-11-28 15:58:38"),
    ("QA: pitch script", "2026-11-28 15:54:22", "2026-11-28 16:00:17"),
    ("Ground-verify: pitch video", "2026-11-28 15:54:25", "2026-11-28 16:23:45"),
    ("QA: pitch video", "2026-11-28 15:54:27", "2026-11-28 16:26:10"),
    ("Ground-verify: phone positioning", "2026-11-28 15:54:30", "2026-11-28 16:15:16"),
    ("QA: phone positioning", "2026-11-28 15:54:32", "2026-11-28 16:20:18"),
    ("Ground-verify: obstruction model", "2026-11-28 15:54:35", "2026-11-28 16:31:47"),
    ("QA: obstruction model", "2026-11-28 15:54:37", "2026-11-28 16:35:11"),
    ("Ground-verify: one-press prototype", "2026-11-28 15:54:40", "2026-11-28 16:19:14"),
    ("QA: one-press prototype", "2026-11-28 15:54:42", "2026-11-28 16:25:03"),
]


def test_replay_1203_merge_batch_gives_two_progress_wakes_then_all_done(tmp_path, monkeypatch):
    adapter, wakes, ids = _replay(tmp_path, monkeypatch, MERGE_1203)
    assert wakes == ["2026-12-03 11:16:00", "2026-12-03 12:07:31", "2026-12-03 12:50:48"]
    assert adapter.sent == [], "origin subscriptions never send the passive per-card ping"
    progress, _, all_done = (ev.text for ev in adapter.handled)
    assert "1 of 6" in progress and "Project merge handoff" in progress
    assert "second line" not in progress, "only the first line of each handoff"
    assert "Still open" in progress and "QA: tag-cleanup pass" in progress
    assert "All 6 cards" in all_done and "Still open" not in all_done
    assert "[SILENT]" in all_done
    for text in (progress, all_done):
        assert not any(tid in text for tid in ids.values()), "no card ids in the wake"
        assert "only what changed" in text, "a wake reports news, not the whole state"
        assert "still pending" in text, "an asked, unanswered question is not re-asked per wake"


def test_replay_1128_batch_gives_two_wakes(tmp_path, monkeypatch):
    adapter, wakes, _ = _replay(tmp_path, monkeypatch, PITCH_1128)
    assert len(wakes) == 2
    assert wakes[-1] == "2026-11-28 16:35:11", "the last completion is the all-done wake"
    assert adapter.sent == []


def test_blocked_wakes_now_once_per_day_and_crashed_stays_silent(tmp_path, monkeypatch):
    _board(tmp_path, monkeypatch)
    adapter = RecordingAdapter()
    conn = kbc.connect()
    try:
        tid = _origin_card(conn, "Embed observe", _utc("2026-12-03 14:31:00"))
        with kb.write_txn(conn):
            kb._append_event(conn, tid, "crashed", {"error": "worker exited"})
        _stamp_last_event(conn, tid, _utc("2026-12-03 14:40:00"))
        _tick(monkeypatch, adapter)
        assert adapter.handled == [], "crashed is a retry in flight: no wake"

        assert kb.block_task(conn, tid, reason="needs the cosum API key", kind="needs_input")
        _stamp_last_event(conn, tid, _utc("2026-12-03 15:00:51"))
        _tick(monkeypatch, adapter)
        assert len(adapter.handled) == 1, "blocked wakes the origin chat at once"
        assert "needs the cosum API key" in adapter.handled[0].text

        # A re-block the same day (written directly: a real re-block also trips the loop breaker).
        with kb.write_txn(conn):
            kb._append_event(conn, tid, "blocked", {"reason": "still no key"})
        _stamp_last_event(conn, tid, _utc("2026-12-03 18:00:00"))
        _tick(monkeypatch, adapter)
        assert len(adapter.handled) == 1, "the same card/kind wakes at most once per 24 h"
    finally:
        conn.close()
    assert adapter.sent == []


def test_origin_fail_child_completion_is_silent_but_its_block_wakes(tmp_path, monkeypatch):
    _board(tmp_path, monkeypatch)
    adapter = RecordingAdapter()
    conn = kbc.connect()
    try:
        parent = _origin_card(conn, "Parent", _utc("2026-12-04 09:00:00"))
        _complete(conn, parent, _utc("2026-12-04 09:20:00"))
        _tick(monkeypatch, adapter)
        assert len(adapter.handled) == 1, "a one-card batch is all done at once"

        # A worker of the origin card files follow-ups: they inherit origin_fail.
        child = kb.create_task(conn, title="Child", assignee="worker", parents=[parent])
        other = kb.create_task(conn, title="Other child", assignee="worker", parents=[parent])
        assert [s["delivery_mode"] for s in kbn.list_notify_subs(conn, child)] == ["origin_fail"]
        _complete(conn, child, int(time.time()))
        _tick(monkeypatch, adapter)
        assert len(adapter.handled) == 1, "an origin_fail child's completion never wakes"

        assert kb.block_task(conn, other, reason="flaky test", kind="needs_input")
        _tick(monkeypatch, adapter)
        assert len(adapter.handled) == 2, "an origin_fail child's block wakes the origin chat"
        assert "flaky test" in adapter.handled[-1].text
    finally:
        conn.close()
    assert adapter.sent == []


def test_disabled_origin_push_never_wakes(tmp_path, monkeypatch):
    import gateway.warning_notifications as wn
    monkeypatch.setattr(wn, "effective_user_config", lambda: {"kanban": {"origin_push": {"enabled": False}}})
    adapter, wakes, _ = _replay(tmp_path, monkeypatch, MERGE_1203[:1])
    assert wakes == [] and adapter.sent == []


def _woken(conn, tid):
    import json
    return [json.loads(r["payload"]) for r in conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'origin_woken' ORDER BY id", (tid,))]


def _stalled_batch(conn, titles):
    """Cards of one batch held in ready; the real detector writes their stall events."""
    ids = [_origin_card(conn, title, int(time.time())) for title in titles]
    found = detect_origin_stalls(conn, now=time.time() + 31 * 60, cfg={})
    assert sorted(found) == sorted((tid, "ready") for tid in ids)
    return ids


def test_stalls_of_one_batch_share_one_wake_and_record_origin_woken(tmp_path, monkeypatch):
    _board(tmp_path, monkeypatch)
    adapter = RecordingAdapter()
    conn = kbc.connect()
    try:
        ids = _stalled_batch(conn, ["Fix the lidar bracket", "QA: lidar bracket", "Print the bracket"])
        _tick(monkeypatch, adapter)
        assert len(adapter.handled) == 1, "three stalls of one batch in one tick -> one wake"
        text = adapter.handled[0].text
        for title in ("Fix the lidar bracket", "QA: lidar bracket", "Print the bracket"):
            assert f"Stalled: {title} — waiting to start for 31 min" in text
        assert not any(tid in text for tid in ids)
        for tid in ids:
            stall_id = conn.execute("SELECT id FROM task_events WHERE task_id = ? AND kind = 'origin_stalled'",
                                    (tid,)).fetchone()["id"]
            assert _woken(conn, tid) == [{"reason": "origin_stalled", "event_ids": [stall_id], "batch": "msg-1"}]
        _tick(monkeypatch, adapter)
        assert len(adapter.handled) == 1, "a delivered stall never repeats"
    finally:
        conn.close()
    assert adapter.sent == []


def test_batch_wake_records_origin_woken_for_the_cards_it_reports(tmp_path, monkeypatch):
    adapter, _, ids = _replay(tmp_path, monkeypatch, MERGE_1203[:2])
    conn = kbc.connect()
    try:
        first, second = ids["Project merge"], ids["QA: project merge"]
        done_id = conn.execute("SELECT MAX(id) AS id FROM task_events WHERE task_id = ? AND kind = 'completed'",
                               (second,)).fetchone()["id"]
        assert _woken(conn, second)[-1] == {"reason": "all_done", "event_ids": [done_id], "batch": "msg-1"}
        assert [w["reason"] for w in _woken(conn, first)] == ["progress", "all_done"]
    finally:
        conn.close()
    assert len(adapter.handled) == 2


def test_refused_wake_writes_no_origin_woken_and_retries(tmp_path, monkeypatch):
    _board(tmp_path, monkeypatch)
    conn = kbc.connect()
    try:
        (tid,) = _stalled_batch(conn, ["Fix the lidar bracket"])
        refusing = RefusingAdapter()
        _tick(monkeypatch, refusing)
        assert len(refusing.handled) == 1 and _woken(conn, tid) == [], "no origin_woken without an accepted wake"
        adapter = RecordingAdapter()
        _tick(monkeypatch, adapter)
        assert len(adapter.handled) == 1, "the refused stall is delivered on the next tick"
        assert [w["reason"] for w in _woken(conn, tid)] == ["origin_stalled"]
    finally:
        conn.close()


def test_refused_batch_stall_wake_redelivers_every_absorbed_stall(tmp_path, monkeypatch):
    _board(tmp_path, monkeypatch)
    conn = kbc.connect()
    titles = ["Fix the lidar bracket", "QA: lidar bracket", "Print the bracket"]
    try:
        ids = _stalled_batch(conn, titles)
        refusing = RefusingAdapter()
        _tick(monkeypatch, refusing)
        assert len(refusing.handled) == 1
        adapter = RecordingAdapter()
        _tick(monkeypatch, adapter)
        assert len(adapter.handled) == 1, "the refused batch wake is retried as one wake"
        text = adapter.handled[0].text
        for title in titles:
            assert f"Stalled: {title}" in text, "a stall absorbed into the refused wake is not lost"
        assert all([w["reason"] for w in _woken(conn, tid)] == ["origin_stalled"] for tid in ids)
    finally:
        conn.close()
