"""Fold window: async-delegation completions that land while sibling units still run reach the
user as ONE consolidated turn (one message per burst), capped at ``FOLD_WINDOW_S``."""

import asyncio
import queue
from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.completion_fold import FOLD_WINDOW_S, hold_for_siblings
from gateway.config import Platform
from gateway.run import GatewayRunner
from tools import async_delegation
from tools.process_registry_notifications import RELAY_NOTE, format_process_notification

SESSION_KEY = "agent:main:telegram:dm:12345:678"


class AdmittingHandler(AsyncMock):
    async def _execute_mock_call(self, event, *args, **kwargs):
        result = await super()._execute_mock_call(event, *args, **kwargs)
        event._gateway_accepted = True
        return result


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    import tools.process_registry as pr_module
    monkeypatch.setattr(pr_module, "CHECKPOINT_PATH", tmp_path / "processes.json")
    registry = pr_module.ProcessRegistry()
    registry.completion_queue = queue.Queue()
    monkeypatch.setattr(pr_module, "process_registry", registry)
    async_delegation._reset_for_tests()
    yield registry
    async_delegation._reset_for_tests()


def _runner(adapter):
    runner = object.__new__(GatewayRunner)
    runner._running = True
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner.session_store = SimpleNamespace(_ensure_loaded=lambda: None, _entries={})
    runner._session_source_cache = {}
    runner._completion_delivery_lock = __import__("threading").Lock()
    runner._completion_deliveries_inflight = set()
    runner._completion_deliveries_delivered = OrderedDict()
    runner._completion_delivery_retention = 2048
    runner._background_tasks = set()
    return runner


def _event(delegation_id, **extra):
    return {"type": "async_delegation", "delegation_id": delegation_id, "session_key": SESSION_KEY,
            "goal": f"goal of {delegation_id}", "status": "completed", "summary": f"Result for {delegation_id}",
            "duration_seconds": 1.0, "dispatched_at": 1000.0, "completed_at": 1001.0, **extra}


def _record(delegation_id, status, session_key=SESSION_KEY, parent=None):
    with async_delegation._records_lock:
        async_delegation._records[delegation_id] = {
            "delegation_id": delegation_id, "status": status, "session_key": session_key,
            "parent_session_id": parent, "goal": "g"}


def _one_watcher_pass(monkeypatch, runner):
    calls = 0

    async def _sleep(_delay):
        nonlocal calls
        calls += 1
        if calls >= 2:  # the startup sleep, then one drain pass
            runner._running = False

    monkeypatch.setattr(asyncio, "sleep", _sleep)
    asyncio.run(runner._async_delegation_watcher(interval=0))


def test_completion_waits_for_running_sibling_then_both_arrive_as_one_turn(monkeypatch, isolated):
    _record("deleg_a", "finalizing")  # its own unit: still finalizing while its event is queued
    _record("deleg_b", "running")
    isolated.completion_queue.put(_event("deleg_a"))
    adapter = SimpleNamespace(handle_message=AdmittingHandler())
    runner = _runner(adapter)

    _one_watcher_pass(monkeypatch, runner)
    adapter.handle_message.assert_not_awaited()
    assert isolated.completion_queue.qsize() == 1

    _record("deleg_a", "completed")
    _record("deleg_b", "completed")
    isolated.completion_queue.put(_event("deleg_b"))
    runner._running = True
    _one_watcher_pass(monkeypatch, runner)

    adapter.handle_message.assert_awaited_once()
    text = adapter.handle_message.await_args.args[0].text
    assert "Result for deleg_a" in text and "Result for deleg_b" in text
    assert isolated.completion_queue.empty()


def test_hold_is_capped_at_the_fold_window():
    _record("deleg_b", "running")
    group = [_event("deleg_a")]
    assert hold_for_siblings(group, now=100.0) is True
    assert hold_for_siblings(group, now=100.0 + FOLD_WINDOW_S - 1) is True
    assert hold_for_siblings(group, now=100.0 + FOLD_WINDOW_S) is False


@pytest.mark.parametrize("extra", [{"task_failure_notice": True}, {"origin_session_id": "desktop_tab"}])
def test_early_failure_notices_and_api_deliveries_never_wait(extra):
    _record("deleg_b", "running")
    assert hold_for_siblings([_event("deleg_a", **extra)], now=0.0) is False


def test_siblings_of_another_session_do_not_hold():
    _record("deleg_own", "finalizing", parent="sess_new")
    _record("deleg_old_session", "running", parent="sess_old")  # same chat, session before /new
    _record("deleg_other_chat", "running", session_key="agent:main:telegram:dm:999")
    assert hold_for_siblings([_event("deleg_own", parent_session_id="sess_new")], now=0.0) is False


def test_relay_note_rides_every_result_the_user_may_hear_about():
    single = format_process_notification(_event("deleg_a"))
    batch = format_process_notification(_event("deleg_a", is_batch=True, goals=["g"], results=[
        {"task_index": 0, "status": "completed", "summary": "done"}]))
    process = format_process_notification({"type": "completion", "session_id": "proc_1", "command": "make",
                                           "exit_code": 0, "output": "ok"})
    for text in (single, batch, process):
        assert RELAY_NOTE in text
    assert RELAY_NOTE not in format_process_notification(
        {"type": "heartbeat", "session_id": "proc_1", "command": "make", "output": "tick"})


# A relay turn (self-injected background result) on a chat platform sends its final only: no stream
# bubbles or commentary messages around it. Human turns and the local viewer keep streaming.

def _stream_turn(platform, display_kind, monkeypatch):
    import gateway.stream_consumer as stream_consumer_module
    from gateway.config import StreamingConfig
    from gateway.run_turn_runner import TurnRunner

    monkeypatch.setattr(stream_consumer_module, "GatewayStreamConsumer",
                        lambda **kwargs: SimpleNamespace(stream_deltas_enabled=False, on_delta=lambda _t: None))
    turn = object.__new__(TurnRunner)
    turn._ctx = SimpleNamespace(
        source=SimpleNamespace(platform=platform, chat_id="chat"), persist_user_display_kind=display_kind,
        mute_notification_reply=False, scheduled_heartbeat=False, interim_assistant_messages_enabled=True,
        streaming_tts_consumer_holder=[None], stream_consumer_holder=[None], user_config={},
        resolve_display_setting=lambda *a: None, _run_still_current=lambda: True, progress_queue=None,
        _status_thread_metadata=None, event_message_id=None, _status_adapter=None)
    adapter = SimpleNamespace(SUPPORTS_MESSAGE_EDITING=True)
    turn._runner = SimpleNamespace(
        config=SimpleNamespace(streaming=StreamingConfig(enabled=True)), _delivery_adapter_for=lambda _s: adapter,
        _build_stream_consumer_config=lambda *a, **k: (None, None))
    turn._approval_owner = None
    consumer, _delta_cb, _interim_cb, want_interim = turn._setup_stream_consumer(platform.value)
    return consumer, want_interim


@pytest.mark.parametrize(("platform", "display_kind", "streams"), [
    (Platform.TELEGRAM, None, True),                       # MB's own message: live stream as before
    (Platform.TELEGRAM, "internal_notification", False),   # background result: final only
    (Platform.LOCAL, "internal_notification", True),       # desktop viewer keeps its live stream
])
def test_relay_turn_on_a_chat_platform_sends_its_final_only(monkeypatch, platform, display_kind, streams):
    consumer, want_interim = _stream_turn(platform, display_kind, monkeypatch)
    assert (consumer is not None) is streams
    assert want_interim is streams
