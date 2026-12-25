"""Origin push: batch status wakes for cards a chat created (delivery_mode origin/origin_fail).

Driven through the real notifier tick (``GatewayRunner._kanban_notifier_watcher``) against a temp
board; timestamps are rewritten to the recorded times of real batches so the replay decides
exactly as the live notifier would have.
"""

import asyncio
import calendar
import time

import pytest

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


def test_replay_1203_merge_batch_wakes_once_when_all_done(tmp_path, monkeypatch):
    adapter, wakes, ids = _replay(tmp_path, monkeypatch, MERGE_1203)
    assert wakes == ["2026-12-03 12:50:48"], "a completion in a batch that can still move starts no turn"
    assert adapter.sent == [], "origin subscriptions never send the passive per-card ping"
    text = adapter.handled[0].text
    assert "All 6 cards" in text and "Still open" not in text
    assert "Project merge handoff" in text and "QA: tag-cleanup pass handoff" in text
    assert "second line" not in text, "only the first line of each handoff"
    assert not any(tid in text for tid in ids.values()), "no card ids in the wake"


def test_replay_1128_batch_wakes_once_when_all_done(tmp_path, monkeypatch):
    adapter, wakes, _ = _replay(tmp_path, monkeypatch, PITCH_1128)
    assert wakes == ["2026-11-28 16:35:11"]
    assert adapter.sent == []


def test_guidance_defaults_to_silence_in_every_catalog():
    from agent.i18n import SUPPORTED_LANGUAGES, t
    texts = {t("gateway.kanban.origin.guidance", lang=lang) for lang in SUPPORTED_LANGUAGES}
    assert len(texts) == 1, "every catalog carries the same rule"
    (guidance,) = texts
    assert "The default is no message" in guidance and "[SILENT]" in guidance
    assert "still pending" in guidance, "an asked, unanswered question is not re-asked per wake"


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


def _digest_of(text):
    from gateway.kanban_wake_hold import wake_digest
    return wake_digest(text)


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
            assert _woken(conn, tid) == [
                {"reason": "origin_stalled", "event_ids": [stall_id], "batch": "msg-1", "wake": _digest_of(text)}]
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
        assert _woken(conn, second)[-1] == {
            "reason": "all_done", "event_ids": [done_id], "batch": "msg-1",
            "wake": _digest_of(adapter.handled[-1].text)}
        assert [w["reason"] for w in _woken(conn, first)] == ["all_done"], "its own completion woke nobody"
    finally:
        conn.close()
    assert len(adapter.handled) == 1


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


# -- finished work of a batch that cannot reach all-done --


@pytest.fixture
def board(tmp_path, monkeypatch):
    """``(conn, adapter, tick)`` on a fresh board; ``tick()`` returns the wake texts it caused."""
    _board(tmp_path, monkeypatch)
    adapter = RecordingAdapter()

    def tick(via=adapter):
        before = len(via.handled)
        _tick(monkeypatch, via)
        assert via.sent == [], "origin subscriptions never send the passive per-card ping"
        return [ev.text for ev in via.handled[before:]]

    conn = kbc.connect()
    try:
        yield conn, adapter, tick
    finally:
        conn.close()


def _completed_id(conn, tid):
    return conn.execute("SELECT MAX(id) AS id FROM task_events WHERE task_id = ? AND kind = 'completed'",
                        (tid,)).fetchone()["id"]


def _status(conn, tid, status):
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET status = ? WHERE id = ?", (status, tid))


def _stall(conn, tid, at):
    """The stall event the dispatcher tick wrote for a held ``ready`` card."""
    with kb.write_txn(conn):
        kb._append_event(conn, tid, "origin_stalled", {"stall": "ready", "minutes": 30, "hold": "quota_hold"})
    _stamp_last_event(conn, tid, at)


def test_replay_1223_chat_window_waits_for_its_qa(board):
    conn, _, tick = board
    page = _origin_card(conn, "Cosum chat window", _utc("2026-12-23 17:30:49"))
    qa = _origin_card(conn, "QA: chat window", _utc("2026-12-23 17:31:20"), parents=[page])
    _complete(conn, page, _utc("2026-12-23 19:35:07"), summary="The new chat window is live")
    assert tick() == [] and _woken(conn, page) == [], "its QA still runs: progress starts no turn"
    _complete(conn, qa, _utc("2026-12-23 21:03:07"), summary="The chat window works")
    (text,) = tick()
    assert "All 2 cards" in text
    assert "The new chat window is live" in text and "The chat window works" in text


def test_replay_1223_stalled_qa_brings_the_finished_page_once(board):
    conn, _, tick = board
    page = _origin_card(conn, "Live Strila page", _utc("2026-12-23 17:59:04"))
    qa = _origin_card(conn, "QA: live page", _utc("2026-12-23 17:59:09"), parents=[page])
    _complete(conn, page, _utc("2026-12-23 18:49:55"), summary="The Strila page is live")
    assert kb.get_task(conn, qa).status == "ready"
    assert tick() == []

    _stall(conn, qa, _utc("2026-12-23 19:20:08"))
    (text,) = tick()
    assert "Stalled: QA: live page" in text
    assert "Finished and not reported here yet:\n- done: Live Strila page — The Strila page is live" in text
    assert _woken(conn, page) == [{
        "reason": "finished", "event_ids": [_completed_id(conn, page)], "batch": "msg-1", "wake": _digest_of(text)}]

    assert kb.block_task(conn, qa, reason="needs a login", kind="needs_input")
    (text,) = tick()
    assert "needs a login" in text
    assert "Live Strila page" not in text, "a reported result is not listed again"


def test_stalls_sharing_a_wake_list_the_finished_card_once(board):
    conn, _, tick = board
    done, first, second = (_origin_card(conn, title, int(time.time())) for title in ("Built", "Held A", "Held B"))
    _complete(conn, done, int(time.time()))
    for tid in (first, second):
        _stall(conn, tid, int(time.time()))
    (text,) = tick()
    assert "Stalled: Held A" in text and "Stalled: Held B" in text
    assert text.count("- done: Built") == 1


@pytest.mark.parametrize("with_child", [False, True])
def test_last_movable_card_done_beside_a_stuck_one_wakes_settled(board, with_child):
    conn, _, tick = board
    stuck, other = (_origin_card(conn, title, int(time.time())) for title in ("Card A", "Card B"))
    if with_child:
        _origin_card(conn, "Child of A", int(time.time()), parents=[stuck])
    assert kb.block_task(conn, stuck, reason="needs a key", kind="needs_input")
    (text,) = tick()
    assert "needs a key" in text and "Finished and not reported" not in text

    _complete(conn, other, int(time.time()), summary="B works")
    refusing = RefusingAdapter()
    assert len(tick(refusing)) == 1 and _woken(conn, other) == [], "a refused wake writes nothing"
    (text,) = tick()
    assert f"Nothing else in this request can move right now: 1 of {3 if with_child else 2} cards are done." in text
    assert "- done: Card B — B works" in text
    still_open = text.split("Still open:\n")[1]
    assert "- blocked: Card A" in still_open and ("- todo: Child of A" in still_open) == with_child
    assert _woken(conn, other) == [{
        "reason": "finished", "event_ids": [_completed_id(conn, other)], "batch": "msg-1", "wake": _digest_of(text)}]
    assert tick() == []


def test_repeat_block_inside_a_day_still_reports_new_results(board):
    conn, _, tick = board
    stuck, other = (_origin_card(conn, title, int(time.time())) for title in ("Card A", "Card B"))
    assert kb.block_task(conn, stuck, reason="needs a key", kind="needs_input")
    assert len(tick()) == 1
    _status(conn, stuck, "running")
    _complete(conn, other, int(time.time()))
    assert tick() == [], "A runs again"
    _status(conn, stuck, "blocked")
    with kb.write_txn(conn):
        kb._append_event(conn, stuck, "blocked", {"reason": "still no key"})
    (text,) = tick()
    assert "Nothing else in this request can move" in text and "- done: Card B" in text
    assert "still no key" not in text, "the same card/kind is announced once per 24 h"


@pytest.mark.parametrize("status", ["ready", "running", "review", "todo"])
def test_batch_with_a_movable_card_does_not_settle(board, status):
    conn, _, tick = board
    outside = kb.create_task(conn, title="Outside the batch", assignee="worker")
    _status(conn, outside, "running")
    stuck, other = (_origin_card(conn, title, int(time.time())) for title in ("Card A", "Card B"))
    movable = _origin_card(conn, "Card C", int(time.time()), parents=[outside] if status == "todo" else [])
    _status(conn, movable, status)
    assert kb.block_task(conn, stuck, reason="needs a key", kind="needs_input")
    assert len(tick()) == 1
    _complete(conn, other, int(time.time()))
    assert kb.get_task(conn, movable).status == status
    assert tick() == [] and _woken(conn, other) == []


def test_todo_card_whose_parents_are_done_can_move(board):
    conn, _, tick = board
    parent = _origin_card(conn, "Parent", int(time.time()))
    child = _origin_card(conn, "Child", int(time.time()), parents=[parent])
    _complete(conn, parent, int(time.time()))
    _status(conn, child, "todo")  # the moment before the dispatcher promotes it
    assert tick() == [] and _woken(conn, parent) == []


def test_dependency_cycle_ends_and_counts_as_movable(board):
    conn, _, tick = board
    done, one, two = (_origin_card(conn, title, int(time.time())) for title in ("Built", "One", "Two"))
    with kb.write_txn(conn):
        conn.executemany("INSERT INTO task_links (parent_id, child_id) VALUES (?, ?)", [(one, two), (two, one)])
    _complete(conn, done, int(time.time()))
    for tid in (one, two):
        _status(conn, tid, "todo")
    assert tick() == []


# -- one wake per batch per budget pause --

CLOSED = "quota_hold: anthropic quota mode closed needs P4 (card P2)"


@pytest.fixture
def at(monkeypatch):
    """``at(stamp)`` sets the local clock (UTC) that wake texts are rendered with."""
    from datetime import UTC, datetime

    def set_clock(stamp):
        moment = datetime.fromtimestamp(_utc(stamp), tz=UTC)
        monkeypatch.setattr("hermes_time.now", lambda: moment)
        return _utc(stamp)
    return set_clock


def _budget_stall(conn, tid, when, lifts, hold=CLOSED):
    payload = {"stall": "ready", "minutes": 30, "hold": hold}
    with kb.write_txn(conn):
        kb._append_event(conn, tid, "origin_stalled", {**payload, "retry_at": _utc(lifts)} if lifts else payload)
    _stamp_last_event(conn, tid, when)


def _cards(conn, *titles):
    return [_origin_card(conn, title, _utc("2026-12-21 20:40:00")) for title in titles]


def test_replay_1221_closed_quota_mode_wakes_once_per_lift_time(board, at):
    """Batch 18156: four stall instants of one closed quota mode, whose lift time moved once."""
    conn, _, tick = board
    cards = _cards(conn, "One", "Two", "Three", "Four", "Five")
    now = at("2026-12-21 21:12:50")
    for tid in cards[:2]:
        _budget_stall(conn, tid, now, "2026-12-22 00:50:00")
    (first,) = tick()
    assert "Stalled: One" in first and "Stalled: Two" in first
    assert first.count("needs P4 (card P2)), lifts at 2026-12-22 00:50") == 2

    moved = "2026-12-26 04:00:00"
    _budget_stall(conn, cards[2], at("2026-12-21 22:34:24"), moved)
    (second,) = tick()
    assert "Stalled: Three" in second and "lifts at 2026-12-26 04:00" in second

    _budget_stall(conn, cards[3], at("2026-12-21 22:45:30"), moved)
    assert tick() == []
    _budget_stall(conn, cards[4], at("2026-12-21 23:03:49"), moved, hold=CLOSED.replace("card P2", "card P1"))
    assert tick() == [], "the card's own priority does not make it another pause"
    assert [len(_woken(conn, tid)) for tid in cards] == [1, 1, 1, 0, 0]
    assert tick() == [], "a skipped stall is consumed, not retried"


def test_lift_time_today_has_no_date(board, at):
    conn, _, tick = board
    (tid,) = _cards(conn, "One")
    _budget_stall(conn, tid, at("2026-12-22 00:10:00"), "2026-12-22 00:50:00")
    (text,) = tick()
    assert "lifts at 00:50" in text


def test_refused_budget_wake_leaves_no_stamp(board, at):
    conn, _, tick = board
    one, two = _cards(conn, "One", "Two")
    _budget_stall(conn, one, at("2026-12-21 21:12:50"), "2026-12-22 00:50:00")
    assert len(tick(via=RefusingAdapter())) == 1
    for tid in (one, two):
        assert "origin_hold_episodes" not in kbn.list_notify_subs(conn, tid)[0]["delivery_metadata"]
    _budget_stall(conn, two, at("2026-12-21 21:13:50"), "2026-12-22 00:50:00")
    (text,) = tick()
    assert "Stalled: One" in text and "Stalled: Two" in text


def test_two_pauses_in_one_tick_are_both_remembered(board, at):
    conn, _, tick = board
    cards = _cards(conn, "One", "Two", "Three", "Four")
    lifts = ["2026-12-22 00:50:00", "2026-12-26 04:00:00"]
    now = at("2026-12-21 21:12:50")
    for tid, lift in zip(cards[:2], lifts):
        _budget_stall(conn, tid, now, lift)
    assert len(tick()) == 1
    for tid, lift in zip(cards[2:], lifts):
        _budget_stall(conn, tid, now + 600, lift)
    assert tick() == []


def test_every_batch_hears_about_the_pause_itself(board, at):
    conn, _, tick = board
    (parent,) = _cards(conn, "Parent")
    now = at("2026-12-21 21:12:50")
    _budget_stall(conn, parent, now, "2026-12-22 00:50:00")
    assert len(tick()) == 1
    # A later chat turn adds a card under it: the new sub starts from a copy of the parent's metadata.
    child = _origin_card(conn, "Child", now + 60, batch="msg-2", parents=[parent])
    assert "origin_hold_episodes" in kbn.list_notify_subs(conn, child)[0]["delivery_metadata"]
    _budget_stall(conn, child, now + 600, "2026-12-22 00:50:00")
    (text,) = tick()
    assert "Stalled: Child" in text


@pytest.mark.parametrize("hold", [None, "active_pr", "quota_hold: in-flight cap anthropic 8/8 (card P2)"])
def test_a_stall_that_is_no_budget_pause_wakes_for_every_card(board, at, hold):
    conn, _, tick = board
    now = at("2026-12-21 21:12:50")
    for i, tid in enumerate(_cards(conn, "One", "Two")):
        _budget_stall(conn, tid, now + i * 600, None, hold=hold)
        assert len(tick()) == 1


def test_gave_up_gives_the_failure_count_and_never_the_workers_last_output(board):
    conn, _, tick = board
    quoted = "Worker's last output: Provider said: Cyber safeguards flagged this message."
    gave_up, unknown = (_origin_card(conn, title, int(time.time())) for title in ("Card A", "Card B"))
    with kb.write_txn(conn):
        kb._append_event(conn, gave_up, "gave_up", {"error": quoted, "failures": 2})
        kb._append_event(conn, unknown, "gave_up", {"error": quoted})
    text = "\n".join(tick())
    assert "Gave up: Card A — it failed 2 times in a row\n" in text
    assert "Gave up: Card B — no reason recorded\n" in text
    assert "Provider said" not in text
