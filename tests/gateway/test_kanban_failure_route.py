"""``cron.failure_route`` and Kanban: a card that gave up goes to the command, not to its chat."""

import asyncio
import json

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_notify as kbn
from tests.cron.test_cron_failure_route import Router
from tests.gateway.test_kanban_notifier import RecordingAdapter, _make_runner, _run_one_notifier_tick


def _tick_with_event(tmp_path, monkeypatch, cfg: dict, kind: str) -> tuple[str, list]:
    """One notifier tick over a subscribed card that just got *kind*: (card id, chat messages)."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "board.db"))
    (tmp_path / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    kb.init_db()
    conn = kbc.connect()
    try:
        task_id = kb.create_task(conn, title="build it", assignee="worker")
        kbn.add_notify_sub(conn, task_id=task_id, platform="telegram", chat_id="chat-1")
        kb._append_event(conn, task_id, kind=kind, payload={"failures": 2, "error": "worker exploded"})
    finally:
        conn.close()
    adapter = RecordingAdapter()
    asyncio.run(_run_one_notifier_tick(monkeypatch, _make_runner(adapter)))
    return task_id, adapter.sent


@pytest.mark.parametrize("rc,pings", [(0, 0), (3, 1)])
def test_a_card_that_gave_up_is_routed(tmp_path, monkeypatch, rc, pings):
    router = Router(tmp_path, rc=rc)
    task_id, sent = _tick_with_event(tmp_path, monkeypatch, router.config(), "gave_up")
    (call,) = router.calls
    assert (call["source"], call["job_id"], call["job_name"]) == ("kanban", task_id, "build it")
    assert "gave up after 2 attempts: worker exploded" in call["text"]
    assert len(sent) == pings


@pytest.mark.parametrize("kind", ["crashed", "timed_out"])
def test_a_retry_in_flight_is_silent_while_a_route_is_set(tmp_path, monkeypatch, kind):
    router = Router(tmp_path)
    _task_id, sent = _tick_with_event(tmp_path, monkeypatch, router.config(), kind)
    assert router.calls == [] and sent == []


@pytest.mark.parametrize("kind", ["gave_up", "crashed", "timed_out"])
def test_without_a_route_the_chat_gets_the_ping(tmp_path, monkeypatch, kind):
    _task_id, sent = _tick_with_event(tmp_path, monkeypatch, {}, kind)
    assert len(sent) == 1
