"""A board wake whose turn fails on the provider is held and retried; the chat never sees the error."""
import asyncio
import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent.i18n import t
from gateway import kanban_wake_hold as kwh
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.kanban_watchers_notifier import _KanbanNotification
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent
from gateway.session import SessionEntry, SessionSource, build_session_key
from gateway.turn_context import TurnContext

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "wakes_2026-12-22.json").read_text())
ERRORS = FIXTURE["errors"]


class Clock:
    now = 1_000_000.0

    def __call__(self):
        return self.now


class Adapter(BasePlatformAdapter):
    async def connect(self, **kwargs):
        return True

    async def disconnect(self):
        pass

    async def get_chat_info(self, chat_id):
        return {"name": "fixture", "type": "group"}

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        self.sent.append(((metadata or {}).get("thread_id"), content))
        return SendResult(success=True, message_id=str(len(self.sent)))

    async def send_typing(self, chat_id, metadata=None):
        pass


def failure(reason="billing", **extra):
    error = ERRORS.get(reason, f"HTTP 403: {reason}")
    return {"failed": True, "failure_reason": reason, "error": error, "final_response": error,
            "messages": [], "tools": [], "history_offset": 0, "last_prompt_tokens": 0, "api_calls": 1, **extra}


def success(text="answer"):
    return {"final_response": text, "messages": [], "tools": [], "history_offset": 0,
            "last_prompt_tokens": 0, "api_calls": 1}


def source_for(thread="671"):
    return SessionSource(platform=Platform.TELEGRAM, chat_id="-100", chat_type="group", thread_id=thread, user_id="7")


def origin_text(*parts):
    return "\n\n".join([t("gateway.kanban.origin.header"), *parts, t("gateway.kanban.origin.guidance")])


class Rig:
    """Real handler, real adapter pipeline, real notifier wake; only the agent run is a stub."""

    def __init__(self, monkeypatch, tmp_path, history=()):
        import agent.model_metadata as mm
        import gateway.run as gr
        monkeypatch.setattr(gr, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "fake"})
        monkeypatch.setattr(mm, "get_model_context_length", lambda *a, **k: 100_000)
        monkeypatch.setenv("TELEGRAM_HOME_CHANNEL", "-100")  # no first-message onboarding notice
        self.clock, self.turns, self.result = Clock(), [], failure()
        runner = self.runner = gr.GatewayRunner(GatewayConfig())
        runner._is_user_authorized = lambda s: True
        runner._session_db = MagicMock()
        runner._recover_telegram_topic_thread_id = lambda s: None
        runner._should_send_voice_reply = lambda *a, **k: False
        runner._schedule_usage_limit_offer = MagicMock()
        runner._turn_leases = None
        runner.hooks = MagicMock(emit=AsyncMock(), emit_collect=AsyncMock(return_value=[]))
        runner._session_key_for_source = build_session_key
        store = runner.session_store = MagicMock()
        store._generate_session_key.side_effect = build_session_key
        store.get_or_create_session.side_effect = lambda source, *a, **k: SessionEntry(
            session_key=build_session_key(source), session_id=f"s{source.thread_id}",
            created_at=datetime(2026, 1, 1), updated_at=datetime(2026, 1, 2), platform=source.platform,
            chat_type="group")
        store.load_transcript.return_value = list(history)
        store.has_platform_message_id.return_value = False
        store.transcript_tail_role.return_value = "assistant"

        async def run_agent(**kw):
            self.turns.append(kw)
            result = self.result(kw) if callable(self.result) else self.result
            if isinstance(result, BaseException):
                raise result
            return dict(result)
        runner._run_agent = run_agent
        self.adapter = Adapter(PlatformConfig(enabled=True), Platform.TELEGRAM)
        self.adapter.sent = []
        self.adapter.gateway_runner = runner
        self.adapter.set_message_handler(runner._handle_message)
        runner.adapters = {Platform.TELEGRAM: self.adapter}
        self.restart()

    @property
    def sent(self):
        return self.adapter.sent

    @property
    def hold(self):
        return self.runner._kanban_wake_hold

    def restart(self):
        self.runner._kanban_wake_hold = kwh.WakeHold(self.clock)

    async def settle(self):
        for _ in range(50):
            tasks = [x for x in self.adapter._background_tasks if not x.done()]
            if not tasks:
                return
            await asyncio.wait(tasks, timeout=5)
        raise AssertionError("adapter tasks never finished")

    async def wake(self, text, thread="671"):
        """The notifier's own ``wake()`` for one subscription."""
        note = object.__new__(_KanbanNotification)
        note.__dict__.update(
            runner=self.runner, adapter=self.adapter, plat=Platform.TELEGRAM, is_push_adapter=True, synth=text,
            wake_diagnostic=False, session_key="", sub_profile=None, task_id="t_x",
            sub={"chat_id": "-100", "thread_id": thread, "chat_type": "group", "user_id": "7"})
        note._log_woke = lambda: None
        await note.wake()
        await self.settle()

    async def fifo_wake(self, text, thread="671"):
        """What the session FIFO runs for an admitted wake: the event carries only its identity."""
        event = MessageEvent(text=text, source=source_for(thread), internal=True,
                             message_id=json.dumps(["kanban-wake", "k", "1"], separators=(",", ":")))
        reply = await self.runner._handle_message(event)
        if reply:
            self.sent.append((thread, reply))

    async def user(self, text="hi", thread="671"):
        await self.adapter.handle_message(MessageEvent(text=text, source=source_for(thread), message_id="9"))
        await self.settle()

    async def tick(self):
        await kwh.retry_held_wakes(self.runner)
        await self.settle()

    async def entry(self, thread="671"):
        return (await self.hold.entries()).get(build_session_key(source_for(thread)))


@pytest.fixture
def rig(monkeypatch, tmp_path):
    return Rig(monkeypatch, tmp_path)


@pytest.mark.asyncio
async def test_incident_replay_sends_no_error_and_one_merged_wake_per_thread(rig):
    wakes = [(w["at"], r["thread"], r["failure_reason"], n)
             for n, (w, r) in enumerate(zip(FIXTURE["wakes"], FIXTURE["failed_replies"]))]
    for at, thread, reason, n in wakes:
        rig.clock.now, rig.result = at, failure(reason)
        await rig.wake(origin_text(f"card {n} gave up"), thread)
    rig.result = failure("format_error")
    while rig.clock.now < FIXTURE["first_success_at"]:
        await rig.tick()
        rig.clock.now += 60
    assert rig.sent == []
    failed_turns = len(rig.turns)
    assert failed_turns < 2 * len(wakes)

    rig.result = lambda kw: success("answered")
    for _ in range(31):
        await rig.tick()
        rig.clock.now += 60
    threads = {thread for _, thread, _, _ in wakes}
    assert sorted(thread for thread, _ in rig.sent) == sorted(threads)
    answered = {kw["source"].thread_id: kw["message"] for kw in rig.turns[failed_turns:]}
    assert len(rig.turns) - failed_turns == len(threads) == 5
    for thread in threads:
        mine = [n for _, th, _, n in wakes if th == thread]
        assert all(f"card {n} gave up" in answered[thread] for n in mine)
    assert answered["671"].count("gave up") == 17
    assert answered["671"].count(t("gateway.kanban.origin.header")) == 1
    assert await rig.hold.entries() == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["wake", "fifo_wake"])
@pytest.mark.parametrize("reason", ["billing", "auth", "format_error"])
@pytest.mark.parametrize("rows", [0, 60])
async def test_failed_wake_is_held_on_both_paths(monkeypatch, tmp_path, path, reason, rows):
    history = [{"role": ("user", "assistant")[i % 2], "content": "x"} for i in range(rows)]
    rig = Rig(monkeypatch, tmp_path, history)
    rig.result = failure(reason, usage_limit={"provider": "anthropic"})
    await getattr(rig, path)(origin_text("card gave up"))
    assert len(rig.turns) == 1
    assert rig.sent == []
    rig.runner._schedule_usage_limit_offer.assert_not_called()
    entry = await rig.entry()
    assert entry["parts"] == ["card gave up"]
    assert entry["next_try"] == rig.clock.now + 15 * 60


@pytest.mark.asyncio
async def test_a_provider_exception_holds_the_wake_and_a_bug_does_not(rig):
    rig.result = type("ApiError", (Exception,), {"status_code": 402})("HTTP 402")
    await rig.wake(origin_text("one"))
    assert rig.sent == [] and (await rig.entry())["parts"] == ["one"]
    rig.result = RuntimeError("bug")
    await rig.wake(origin_text("two"), "5")
    assert len(rig.sent) == 1 and await rig.entry("5") is None


@pytest.mark.asyncio
async def test_turns_that_must_still_reply(rig):
    await rig.user()
    assert len(rig.sent) == 1, "the user's own failing message keeps its error reply"
    rig.result = success("done")
    await rig.wake(origin_text("fine"))
    assert rig.sent[1:] == [("671", "done")]
    rig.result = failure("context_overflow")
    await rig.wake(origin_text("too long"))
    assert len(rig.sent) == 3
    assert await rig.entry() is None


@pytest.mark.asyncio
async def test_failed_store_write_keeps_the_error_reply(rig, monkeypatch):
    monkeypatch.setattr(kwh, "_write_state", MagicMock(side_effect=OSError("disk full")))
    await rig.wake(origin_text("card gave up"))
    assert len(rig.sent) == 1
    assert await rig.entry() is None


def queued(rig, first, pending):
    """The in-band follow-up lane: *first* has finished, *pending* runs next."""
    runner = rig.runner
    runner._run_agent_deliver_first_response = AsyncMock()
    runner._refresh_agent_cache_message_count = AsyncMock()
    runner._prepare_profile_scoped_inbound_message_text = AsyncMock(return_value=pending.text)
    runner._hmwa_close_failed_turn = AsyncMock()
    key = build_session_key(pending.source)
    ctx = TurnContext(source=pending.source, context_prompt="", session_key=key, session_id="s671",
                      run_generation=1, history=[], board_wake=first)
    return lambda result: runner._run_agent_queued_followup(
        ctx, MagicMock(_active_sessions={}), pending.text, pending, result["final_response"], result, None)


def wake_event(text):
    event = MessageEvent(text=text, source=source_for(), internal=True)
    kwh.mark_board_wake(event)
    return event


@pytest.mark.asyncio
async def test_user_message_queued_behind_a_failed_wake_gets_its_reply(rig):
    wake, user = wake_event(origin_text("one")), MessageEvent(text="hi", source=source_for(), message_id="9")
    rig.result = failure()
    result = await queued(rig, wake, user)(failure())
    rig.runner._run_agent_deliver_first_response.assert_not_awaited()
    assert (await rig.entry())["parts"] == ["one"]
    assert result["error"] == ERRORS["billing"]
    assert not await kwh.settle_turn(rig.runner, wake, wake.source, result), "the user's error is sent"
    assert (await rig.entry())["attempts"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["result", "exception"])
async def test_wake_queued_behind_a_user_turn_is_held_without_touching_that_turn(rig, outcome):
    rig.result = failure() if outcome == "result" else type("E", (Exception,), {"status_code": 402})("402")
    user = MessageEvent(text="hi", source=source_for(), message_id="9")
    first = {**success("for the user"), "already_sent": True}
    result = await queued(rig, None, wake_event(origin_text("one")))(first)
    rig.runner._run_agent_deliver_first_response.assert_awaited_once()
    rig.runner._hmwa_close_failed_turn.assert_awaited_once()
    assert result["final_response"] == "for the user"
    assert (await rig.entry())["parts"] == ["one"]
    assert not await kwh.settle_turn(rig.runner, user, user.source, result)


def test_a_wake_that_absorbed_user_text_owes_a_reply():
    event = wake_event("wake")
    assert kwh.is_board_wake(event)
    event.text += "\nand a question from the user"
    assert not kwh.is_board_wake(event)


@pytest.mark.asyncio
async def test_new_wakes_join_a_held_route_without_a_turn(rig):
    await rig.wake(origin_text("one"))
    for text in (origin_text("two"), origin_text("two"), "bare text"):
        await rig.wake(text)
    assert len(rig.turns) == 1
    assert (await rig.entry())["parts"] == ["one", "two", "bare text"]


@pytest.mark.asyncio
async def test_oldest_parts_give_way_to_a_more_line(rig):
    await rig.wake(origin_text("p0"))
    for n in range(1, 43):
        await rig.wake(origin_text(f"p{n}"))
    entry = await rig.entry()
    assert entry["parts"] == [f"p{n}" for n in range(3, 43)]
    assert t("gateway.kanban.origin.more", count=3) in kwh.merged_text(entry)


@pytest.mark.asyncio
async def test_restart_with_an_entry_in_flight_retries_it(rig):
    await rig.wake(origin_text("one"))
    key = build_session_key(source_for())
    rig.clock.now += 15 * 60
    assert await rig.hold.start_retry(key)
    rig.restart()
    rig.result = success()
    await rig.tick()
    assert rig.sent == []
    rig.clock.now += 30 * 60
    await rig.tick()
    assert [text for _, text in rig.sent] == ["answer"]
    assert await rig.entry() is None


@pytest.mark.asyncio
async def test_part_added_during_a_retry_survives_and_a_failed_retry_adds_nothing(rig):
    await rig.wake(origin_text("one"))
    rig.clock.now += 15 * 60
    await rig.tick()
    entry = await rig.entry()
    assert entry["parts"] == ["one"] and entry["attempts"] == 2 and entry["inflight"] is None
    assert entry["next_try"] == rig.clock.now + 30 * 60

    key = build_session_key(source_for())
    rig.clock.now += 30 * 60
    text, _ = await rig.hold.start_retry(key)
    await rig.wake(origin_text("late"))
    await rig.hold.answered(key, text, ok=True)
    assert (await rig.entry())["parts"] == ["late"]
    rig.result = success()
    await rig.tick()
    assert "late" in rig.turns[-1]["message"] and "one" not in rig.turns[-1]["message"].split("\n\n")
    assert await rig.entry() is None


@pytest.mark.asyncio
async def test_refused_admission_and_missing_adapter_keep_the_entry(rig):
    await rig.wake(origin_text("one"))
    rig.clock.now += 15 * 60
    rig.runner.adapters = {}
    await rig.tick()
    rig.runner.adapters = {Platform.TELEGRAM: rig.adapter}
    rig.runner._draining = True
    await rig.tick()
    entry = await rig.entry()
    assert entry["parts"] == ["one"] and entry["inflight"] is None and len(rig.turns) == 1
    assert entry["next_try"] == rig.clock.now + 60


@pytest.mark.asyncio
async def test_successful_user_turn_makes_the_entry_due(rig):
    await rig.wake(origin_text("one"))
    await rig.user()
    await rig.tick()
    assert len(rig.turns) == 2, "a failed user turn does not"
    rig.result = success()
    await rig.user()
    await rig.tick()
    assert len(rig.turns) == 4 and "one" in rig.turns[-1]["message"]
    assert await rig.entry() is None


@pytest.mark.asyncio
async def test_24h_routes_once_and_never_falls_back_to_chat(rig, monkeypatch):
    from cron import failure_route
    routed = MagicMock(return_value=None)
    monkeypatch.setattr(failure_route, "route_event", routed)
    await rig.wake(origin_text("one"))
    for _ in range(60):
        rig.clock.now += 30 * 60
        await rig.tick()
    routed.assert_called_once()
    payload = routed.call_args.args[0]
    assert (payload["source"], payload["job_id"], payload["text"]) == ("gateway", "kanban-wake", ERRORS["billing"])
    assert rig.sent == []
    assert (await rig.entry())["attempts"] > 40, "retries go on"


def unregistered_platform(rig, monkeypatch):
    real = SessionSource.from_dict
    monkeypatch.setattr(SessionSource, "from_dict", lambda data: real({**data, "platform": "gone_platform"}))


def unserved_profile(rig, monkeypatch):
    from gateway.profile_routing import ProfileRouteRejected
    rig.runner._resolve_profile_home_for_source = MagicMock(side_effect=ProfileRouteRejected("route", "gone"))


@pytest.mark.asyncio
@pytest.mark.parametrize("breakage", [unregistered_platform, unserved_profile])
async def test_24h_routes_once_when_the_chat_can_no_longer_be_resolved(rig, monkeypatch, breakage):
    """The card must not depend on what broke, and it uses the gateway's own failure route."""
    from cron import failure_route
    from hermes_constants import get_process_hermes_home
    (get_process_hermes_home() / "config.yaml").write_text("cron:\n  failure_route:\n    command: [own-router]\n")
    routed = MagicMock(return_value={"card": "t_1"})
    monkeypatch.setattr(failure_route, "route_event", routed)
    await rig.wake(origin_text("one"))
    breakage(rig, monkeypatch)
    rig.clock.now += 23 * 3600
    await rig.tick()
    routed.assert_not_called()
    for _ in range(20):
        rig.clock.now += 30 * 60
        await rig.tick()
    routed.assert_called_once()
    payload, config = routed.call_args.args
    assert payload["text"] == ERRORS["billing"]
    assert config["cron"]["failure_route"]["command"] == ["own-router"]
    entry = await rig.entry()
    assert entry["routed"] and entry["parts"] == ["one"] and rig.sent == []


@pytest.mark.asyncio
@pytest.mark.parametrize("breakage", [unregistered_platform, unserved_profile])
async def test_a_retry_that_cannot_start_warns_once_per_interval(rig, monkeypatch, caplog, breakage):
    await rig.wake(origin_text("one"))
    with monkeypatch.context() as broken:
        resolve = rig.runner._resolve_profile_home_for_source
        breakage(rig, broken)
        rig.clock.now += 15 * 60
        for interval in (1, 2):
            for _ in range(20):
                await rig.tick()
                rig.clock.now += 5
            assert sum("retry for" in r.getMessage() for r in caplog.records) == interval
            rig.clock.now += 30 * 60 - 20 * 5
        rig.runner._resolve_profile_home_for_source = resolve
    rig.result = success()
    await rig.tick()
    assert [text for _, text in rig.sent] == ["answer"], "it recovers on the next interval"


@pytest.mark.asyncio
async def test_turn_is_told_it_is_a_board_wake_and_shows_no_status(rig, monkeypatch):
    from gateway import run_turn_progress
    await rig.wake(origin_text("one"))
    await rig.user()
    wake, user = (kw.get("board_wake") for kw in rig.turns)
    assert wake is not None and user is None
    owner = next(v for v in vars(run_turn_progress).values()
                 if isinstance(v, type) and callable(vars(v).get("_status_callback_sync")))
    monkeypatch.setattr("gateway.run._send_or_update_status_coro", MagicMock())
    for board_wake, shown in ((wake, 0), (None, 1)):
        me = MagicMock(_ctx=SimpleNamespace(
            mute_notification_reply=False, board_wake=board_wake, source=source_for(),
            _status_thread_metadata=None, user_config={}, _status_adapter=None, _status_chat_id="-100",
            _cleanup_progress=False))
        monkeypatch.setattr(run_turn_progress, "local_viewer_turn", lambda _: False)
        owner._status_callback_sync(me, "lifecycle", "Switching to the fallback model")
        assert me._schedule.call_count == shown
