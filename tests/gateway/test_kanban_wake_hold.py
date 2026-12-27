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


# -- refusals by the model's safety filter --

REFUSALS = json.loads((Path(__file__).parent / "fixtures" / "refused_wakes_2026-12-25.json").read_text())["turns"]
REFUSAL = "Provider said: Cyber safeguards flagged this message."
CLOSED = {"display_kind": "failed_turn"}


def refusal(**extra):
    return failure("content_policy_blocked", error=REFUSAL, final_response=REFUSAL, **extra)


def recorded_wake(turn):
    """The wake text of one recorded turn, still quoting the worker's error as the old planner did."""
    o = "gateway.kanban.origin."
    lines = [t(o + "fail_gave_up", title=turn["gave_up"]["title"], reason=turn["gave_up"]["error"])] \
        if "gave_up" in turn else []
    lines += [t(o + "finished_item", title=title, handoff=f" — {summary}") for title, summary in turn["done"]]
    lines += [t(o + "left_item", status=status, title=title) for status, title in turn.get("left", ())]
    return origin_text("\n".join(lines))


@pytest.fixture
def routed(monkeypatch):
    from cron import failure_route
    route = MagicMock(return_value={"card": "t_1"})
    monkeypatch.setattr(failure_route, "route_event", route)
    return route


def cover(conn, text):
    """Add a card the wake *text* covered; returns a reader of its event kinds."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_notify as kbn
    tid = kb.create_task(conn, title="Card", assignee="worker")
    kbn.record_origin_woken(conn, task_id=tid, platform="telegram", chat_id="-100",
                            payload={"reason": "finished", "event_ids": [1], "wake": kwh.wake_digest(text)})
    return lambda: [r["kind"] for r in conn.execute(
        "SELECT kind FROM task_events WHERE task_id = ? AND kind LIKE 'origin_%'", (tid,))]


@pytest.fixture
def woken(tmp_path, monkeypatch):
    """``woken(text)``: ``cover`` on one pinned board."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "board.db"))
    kb.init_db()
    conn = kbc.connect()
    yield lambda text: cover(conn, text)
    conn.close()


@pytest.fixture
def history(rig, tmp_path):
    """A real transcript behind the rig; ``history()`` lists ``(role, active, text)`` of thread 671."""
    from gateway.session import SessionStore
    from hermes_state import SessionDB
    db = SessionDB(db_path=tmp_path / "history.db")
    db.create_session("s671", source="telegram")
    real = SessionStore(sessions_dir=tmp_path / "sessions", config=GatewayConfig())
    if real._db is not None:
        real._db.close()
    real._db = db
    for name in ("append_to_transcript", "has_platform_message_id", "transcript_tail_role", "retire_wake_turn"):
        setattr(rig.runner.session_store, name, getattr(real, name))

    def rows():
        return [(r["role"], r["active"], r["content"]) for r in db._read_all(
            "SELECT role, active, content FROM messages WHERE role != 'session_meta' ORDER BY id", ())]
    rows.db = db
    yield rows
    db.close()


@pytest.mark.asyncio
async def test_refused_wakes_replay_sends_nothing_and_hands_the_cards_back(rig, routed, woken):
    first, _, third = REFUSALS
    texts = [recorded_wake(first), recorded_wake(third)]
    kinds = [woken(text) for text in texts]
    at = [datetime.fromisoformat(turn["at"]).timestamp() for turn in REFUSALS]

    rig.clock.now, rig.result = at[0], failure(first["failure_reason"])
    await rig.wake(texts[0])
    rig.clock.now, rig.result = max(at[1], at[0] + 15 * 60), refusal()
    await rig.tick()
    assert len(rig.turns) == 2 and rig.sent == []
    await rig.tick()
    rig.clock.now = at[2]
    await rig.wake(texts[1])
    await rig.tick()
    for _ in range(40):
        rig.clock.now += 60
        await rig.tick()

    assert rig.sent == []
    assert len(rig.turns) == 5, "one held turn, then a full and a reduced try for each refused wake"
    for reduced, title in ((rig.turns[2]["message"], "Card C"), (rig.turns[4]["message"], "Card G")):
        assert title in reduced
        assert "Provider said" not in reduced and "summary" not in reduced
        assert t("gateway.kanban.origin.held_note", time="@").split("@")[0] not in reduced
    assert [kind() for kind in kinds] == [["origin_unheard"], ["origin_unheard"]]
    assert await rig.hold.entries() == {}
    assert routed.call_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["wake", "fifo_wake"])
async def test_answered_reduced_retry_reaches_the_chat(rig, routed, woken, path):
    text = origin_text("- done: Card A — private words")
    kinds = woken(text)
    rig.result = refusal()
    await getattr(rig, path)(text)
    rig.result = success()
    await rig.tick()
    assert "- done: Card A" in rig.turns[-1]["message"] and "private words" not in rig.turns[-1]["message"]
    assert [reply for _, reply in rig.sent] == ["answer"]
    assert await rig.entry() is None and kinds() == ["origin_woken"]
    routed.assert_not_called()


async def refuse_twice(rig, refused, late):
    """*refused* is refused in full and reduced; *late* joins the entry during the reduced retry."""
    rig.result = refusal()
    await rig.wake(refused)
    run = rig.runner._run_agent

    async def run_agent(**kw):
        await rig.hold.absorb(build_session_key(source_for()), late)
        return await run(**kw)
    rig.runner._run_agent = run_agent
    await rig.tick()
    rig.runner._run_agent = run


@pytest.mark.asyncio
@pytest.mark.parametrize("broken", [None, "route"])
async def test_second_refusal_routes_once_and_keeps_later_parts(rig, routed, woken, broken):
    if broken == "route":
        routed.side_effect = OSError("no router")
    refused, late = origin_text("- done: Card A — a"), origin_text("- done: Card B — b")
    kinds, late_kinds = woken(refused), woken(late)
    await refuse_twice(rig, refused, late)

    assert rig.sent == []
    assert kinds() == ["origin_unheard"]
    assert late_kinds() == ["origin_woken"]
    routed.assert_called_once()
    assert routed.call_args.args[0]["text"] == kwh._REFUSED_TWICE
    entry = await rig.entry()
    assert entry["parts"] == ["- done: Card B — b"] and "refused" not in entry
    rig.result = success()
    await rig.tick()
    assert "- done: Card B — b" in rig.turns[-1]["message"], "the later part is sent in full"


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["hermes_cli.kanban_db_notify.retract_origin_woken",
                                    "gateway.kanban_wake_hold._retract_wakes"])
async def test_a_failed_hand_back_keeps_the_entry_and_claims_nothing(rig, routed, woken, monkeypatch, target):
    monkeypatch.setattr(target, MagicMock(side_effect=OSError("disk full")))
    refused, late = origin_text("- done: Card A — a"), origin_text("- done: Card B — b")
    kinds, late_kinds = woken(refused), woken(late)
    await refuse_twice(rig, refused, late)

    assert kinds() == late_kinds() == ["origin_woken"]
    assert rig.sent == []
    routed.assert_not_called()
    entry = await rig.entry()
    assert entry["parts"] == ["- done: Card A — a", "- done: Card B — b"]
    assert entry["refused"] and entry["inflight"] is None
    assert entry["next_try"] == rig.clock.now + kwh.RETRY_SECONDS


@pytest.mark.asyncio
@pytest.mark.parametrize("state_write_fails", [False, True])
async def test_a_failed_hand_back_is_tried_again_after_the_interval(rig, routed, woken, monkeypatch,
                                                                    state_write_fails):
    from hermes_cli import kanban_db_notify as kbn
    text = origin_text("- done: Card A — private words")
    kinds = woken(text)
    rig.result = refusal()
    await rig.wake(text)
    with monkeypatch.context() as broken:
        def retract(conn, digests):
            if state_write_fails:
                broken.setattr(kwh, "_write_state", MagicMock(side_effect=OSError("disk full")))
            raise OSError("disk full")
        broken.setattr(kbn, "retract_origin_woken", retract)
        await rig.tick()
    assert len(rig.turns) == 2 and rig.sent == []

    rig.clock.now += kwh.RETRY_SECONDS - 1
    await rig.tick()
    assert len(rig.turns) == 2 and kinds() == ["origin_woken"]
    routed.assert_not_called()

    rig.clock.now += 1
    await rig.tick()
    await rig.tick()
    assert len(rig.turns) == 3 and "private words" not in rig.turns[-1]["message"]
    assert kinds() == ["origin_unheard"] and rig.sent == []
    routed.assert_called_once()
    assert await rig.entry() is None


@pytest.mark.asyncio
async def test_one_broken_board_does_not_stop_the_others_but_keeps_the_entry(rig, routed, monkeypatch):
    from gateway.kanban_watchers_common import _board_slugs
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    kb.init_db()
    kb.create_board("second")
    broken, healthy = _board_slugs(kb)  # the first one visited breaks
    text = origin_text("- done: Card A — a")
    conns = {slug: kbc.connect(board=slug) for slug in (broken, healthy)}
    try:
        kinds = {slug: cover(conn, text) for slug, conn in conns.items()}
        connect = kbc.connect

        def connect_or_fail(*args, board=None, **kw):
            if board == broken:
                raise OSError("board not writable")
            return connect(*args, board=board, **kw)
        monkeypatch.setattr(kbc, "connect", connect_or_fail)
        rig.result = refusal()
        await rig.wake(text)
        await rig.tick()
        assert kinds[healthy]() == ["origin_unheard"] and kinds[broken]() == ["origin_woken"]
    finally:
        for conn in conns.values():
            conn.close()
    assert (await rig.entry())["parts"] == ["- done: Card A — a"]
    routed.assert_not_called()


@pytest.mark.asyncio
async def test_a_failed_board_listing_keeps_the_entry_until_every_board_is_visited(rig, routed, monkeypatch):
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    kb.init_db()
    kb.create_board("second")
    text = origin_text("- done: Card A — a")
    conn = kbc.connect(board="second")
    try:
        kinds = cover(conn, text)
        rig.result = refusal()
        await rig.wake(text)
        with monkeypatch.context() as broken:
            broken.setattr(kb, "list_boards", MagicMock(side_effect=OSError("too many open files")))
            await rig.tick()
        assert kinds() == ["origin_woken"] and rig.sent == []
        routed.assert_not_called()
        entry = await rig.entry()
        assert entry["parts"] == ["- done: Card A — a"] and entry["refused"] and entry["inflight"] is None
        assert entry["next_try"] == rig.clock.now + kwh.RETRY_SECONDS

        rig.clock.now += kwh.RETRY_SECONDS
        await rig.tick()
        assert kinds() == ["origin_unheard"] and rig.sent == []
    finally:
        conn.close()
    routed.assert_called_once()
    assert await rig.entry() is None


def test_board_listing_fallback_is_logged(monkeypatch, caplog):
    from gateway.kanban_watchers_common import _board_slugs
    from hermes_cli import kanban_db as kb
    monkeypatch.setattr(kb, "list_boards", MagicMock(side_effect=OSError("too many open files")))
    with caplog.at_level("WARNING", logger="gateway.run"):
        assert _board_slugs(kb) == [kb.DEFAULT_BOARD]
    assert "too many open files" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("first_refused, second_refused", [(False, True), (True, True), (True, False)])
async def test_an_answered_retry_clears_only_its_own_refusal(rig, first_refused, second_refused):
    key, source = build_session_key(source_for()), source_for()
    second = origin_text("- done: Card B — b")
    await rig.hold.hold(key, source, origin_text("- done: Card A — a"), "x", refused=first_refused)
    rig.clock.now += kwh.FIRST_RETRY_SECONDS
    text, _ = await rig.hold.start_retry(key)
    assert ("Card A — a" in text) is not first_refused
    if second_refused:
        await rig.hold.hold(key, source, second, "x", refused=True)
    else:
        await rig.hold.absorb(key, second)
    await rig.hold.answered(key, text, ok=True)

    entry = await rig.entry()
    assert entry["parts"] == ["- done: Card B — b"] and bool(entry.get("refused")) is second_refused
    rig.result = success()
    await rig.tick()
    assert "- done: Card B" in rig.turns[-1]["message"]
    assert ("Card B — b" in rig.turns[-1]["message"]) is not second_refused
    assert await rig.entry() is None


@pytest.mark.asyncio
async def test_outage_during_the_reduced_retry_stays_reduced(rig, routed):
    rig.result = refusal()
    await rig.wake("Task t_x done.\nTitle: Card A — words\nResult: private words")
    rig.result = failure()
    await rig.tick()
    await rig.tick()
    assert len(rig.turns) == 2 and rig.sent == []
    rig.clock.now += 30 * 60
    rig.result = success()
    await rig.tick()
    for kw in rig.turns[1:]:
        assert "Title: Card A" in kw["message"] and "words" not in kw["message"]
    assert [reply for _, reply in rig.sent] == ["answer"]


@pytest.mark.asyncio
async def test_entry_stored_before_refusals_were_handled_still_works(rig, routed):
    kwh._write_state({build_session_key(source_for()): {
        "source": source_for().to_dict(), "parts": ["- done: Card A — a"], "since": rig.clock.now, "attempts": 1,
        "next_try": rig.clock.now, "inflight": None, "routed": False, "last_error": "x", "dropped": 1,
        "diagnostic": False}})
    rig.result = refusal()
    await rig.tick()
    await rig.tick()
    assert "Card A — a" in rig.turns[0]["message"] and "Card A — a" not in rig.turns[1]["message"]
    assert rig.sent == [] and await rig.hold.entries() == {}


@pytest.mark.asyncio
async def test_a_refused_user_message_still_gets_its_reply(rig, history):
    rig.result = refusal(agent_persisted=False)
    await rig.user()
    assert len(rig.sent) == 1 and await rig.entry() is None
    assert [active for _, active, _ in history()] == [1, 1]


@pytest.mark.asyncio
async def test_user_message_queued_behind_a_refused_wake_runs_without_its_text(rig, history):
    wake, user = wake_event(origin_text("one")), MessageEvent(text="hi", source=source_for(), message_id="9")
    history.db.append_message("s671", "user", wake.text, display_kind="internal_notification")
    rig.result = success("for the user")
    before = [{"role": "user", "content": "old"}, {"role": "assistant", "content": "reply"}]
    result = await queued(rig, wake, user)(refusal(messages=[*before, {"role": "user", "content": wake.text}]))
    rig.runner._run_agent_deliver_first_response.assert_not_awaited()
    assert result["final_response"] == "for the user"
    assert rig.turns[-1]["history"] == before
    assert history() == [("user", 0, wake.text)]


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["wake", "fifo_wake"])
@pytest.mark.parametrize("outcome", [failure, refusal])
async def test_a_held_wake_leaves_the_live_history(rig, history, path, outcome):
    rig.result = failure(agent_persisted=False)
    await rig.user("question")
    evict = rig.runner._evict_cached_agent = MagicMock()
    rig.result = outcome(agent_persisted=False)
    await getattr(rig, path)(origin_text("card gave up"))
    rows = history()
    assert [(role, active) for role, active, _ in rows] == [
        ("user", 1), ("assistant", 1), ("user", 0), ("assistant", 0)]
    assert "question" in rows[0][2] and "card gave up" in rows[2][2]
    live = history.db._read_all("SELECT id FROM messages WHERE active = 1", ())  # session_meta rows count too
    assert history.db.get_session("s671")["message_count"] == len(live)
    evict.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("raised", [False, True])
async def test_a_wake_held_behind_a_user_turn_leaves_the_live_history(rig, history, raised):
    pending = wake_event(origin_text("one"))
    history.db.append_message("s671", "user", "question")
    history.db.append_message("s671", "assistant", "for the user")
    history.db.append_message("s671", "user", pending.text, display_kind="internal_notification")
    rig.result = type("E", (Exception,), {"status_code": 402})("402") if raised else refusal()
    run = queued(rig, None, pending)
    rig.runner._hmwa_close_failed_turn = AsyncMock(
        side_effect=lambda sid, notice: history.db.append_message(sid, "assistant", notice, **CLOSED))
    await run({**success("for the user"), "already_sent": True})
    assert [active for _, active, _ in history()] == [1, 1, 0, 0]


def test_what_a_failed_wake_takes_out_of_the_history(history):
    """An outage keeps a turn that did something; a refusal takes the whole turn and older failed wakes."""
    db, old, new = history.db, '["kanban-wake","k","1"]', '["kanban-wake","k","2"]'

    def add(role, text, **extra):
        db.append_message("s671", role, text, **extra)
    add("user", "old wake", platform_message_id=old)
    add("assistant", "failed", **CLOSED)
    add("user", "answered wake", platform_message_id='["kanban-wake","k","0"]')
    add("assistant", "answer")
    add("user", "failed question", platform_message_id="9")
    add("assistant", "failed", **CLOSED)
    add("user", "new wake", platform_message_id=new)
    add("assistant", "looking")
    add("tool", "refused card text", tool_name="terminal", tool_call_id="c1")
    add("assistant", "failed", **CLOSED)
    add("user", "next question")
    wake = {"platform_message_id": new, "text": "new wake"}
    assert db.retire_wake_turn("s671", **wake, refused=False) == 0
    assert db.retire_wake_turn("s671", **wake, refused=True) == 6
    assert [text for _, active, text in history() if active] == [
        "answered wake", "answer", "failed question", "failed", "next question"]
    assert db.retire_wake_turn("s671", **wake, refused=True) == 0
