"""Hold Kanban wakes whose chat turn failed on a provider error, and retry them silently.

``deliver_wake`` returns once a wake is *admitted*; the notifier then advances its cursor, so nobody
owned a wake whose turn failed and every one of them posted the raw provider error to the chat. This
module is the only owner of such wakes: the failed turn sends nothing, its text is kept per route,
later wakes for the route join it, and the notifier loop re-sends all of it as ONE wake (15 min after
the failure, then every 30 min, at once after any successful turn on the route). An entry still held
after 24 h goes once to ``cron.failure_route``, so a failure that is no outage still becomes a card.
That needs neither the entry's chat nor its profile: either may be gone, which is why it is stuck.

A refusal by the model's safety filter is not an outage: the same text may be refused again. The next
tick retries it once, reduced to card titles and states. A second refusal hands the cards back to the
brief (their ``origin_woken`` rows become ``origin_unheard``) and tells ``cron.failure_route``; the chat
sees neither. If a board cannot be written, the entry stays and the reduced retry repeats. A held or
handed-back wake also leaves the live history: held text is sent again later, and refused text could
get later turns refused.

State is one JSON value in the ``state_meta`` table of the gateway process's own home (a turn may run
in another profile's scope). A wake counts as held only once that write landed: if it fails, the turn
answers as it did before and the notifier rewinds, so nothing is lost silently.

Entry: ``{source, parts, since, attempts, next_try, inflight, routed, last_error, dropped, diagnostic}``,
plus, only when they apply (older entries have none of them): ``refused`` (send the reduced text),
``bare`` (digests of the parts that came without the origin header), ``dropped_wakes`` (digests of the
parts counted in ``dropped``), ``inflight.refused_since`` (another wake was refused while this retry was
out, so an answer to the retry does not clear ``refused``).
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import logging
import time
import weakref
from datetime import datetime
from typing import Any, Callable, Optional

from agent.i18n import t

logger = logging.getLogger(__name__)

STATE_KEY = "gateway.kanban_wake.held.v1"
FIRST_RETRY_SECONDS = 15 * 60
RETRY_SECONDS = 30 * 60
REFUSED_RETRY_SECONDS = 60
ESCALATE_SECONDS = 24 * 3600
MAX_PARTS = 40

# Not ``is_context_overflow_failure``: it reads any 400 on a session over 50 messages as overflow, and
# a provider's usage cap arrives as a 400.
PROVIDER_FAILURE_REASONS = frozenset({
    "billing", "auth", "auth_permanent", "rate_limit", "upstream_rate_limit", "upstream_blocked", "overloaded",
    "server_error", "timeout", "ssl_cert_verification", "model_not_found", "model_entitlement",
    "provider_policy_blocked", "format_error", "unknown",
})
REFUSAL_REASON = "content_policy_blocked"
_REFUSED_ONCE = "The model's safety filter refused a chat update."
_REFUSED_TWICE = "The model's safety filter refused a chat update twice; its cards went back to the brief."
_FIFO_IDENTITY_PREFIX = '["kanban-wake",'
# On a turn's result: this turn's wake bookkeeping is done ("held" = its reply must not be sent).
_SETTLED = "_board_wake_settled"


def is_board_wake(event: Any) -> bool:
    """True for a Kanban wake on a messaging route (session FIFO or adapter path)."""
    if event is None or getattr(event, "internal", False) is not True:
        return False
    from gateway.config import Platform
    from gateway.session_detached import detached_route_of
    source = event.source
    if source is None or source.platform in (Platform.LOCAL, Platform.API_SERVER) or detached_route_of(source):
        return False
    if str(event.message_id or "").startswith(_FIFO_IDENTITY_PREFIX):
        return True
    # A queued adapter-path event can absorb the user's next message. That turn owes the user a reply.
    return (bool((event.metadata or {}).get("board_wake")) and not event.media_urls
            and event.text == getattr(event, "_board_wake_text", event.text))


def mark_board_wake(event: Any) -> None:
    """Stamp an adapter-path wake; the FIFO path is recognised by its identity."""
    event.metadata["board_wake"] = True
    event._board_wake_text = event.text


def wake_turn_kwargs(event: Any) -> dict:
    """``_run_agent`` keywords telling the turn it is a board wake (none for any other turn)."""
    return {"board_wake": event} if is_board_wake(event) else {}


def _failure_reason(result: Any) -> str:
    if not isinstance(result, dict) or not result.get("failed") or result.get("compression_exhausted"):
        return ""
    reason = result.get("failure_reason")
    return str(getattr(reason, "value", reason) or "")


def provider_failure(result: Any) -> bool:
    return _failure_reason(result) in PROVIDER_FAILURE_REASONS


def _digest(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def wake_part(text: str) -> str:
    """*text* without the origin header and guidance; a text without that header is kept whole."""
    header, guidance = t("gateway.kanban.origin.header"), t("gateway.kanban.origin.guidance")
    body = text.strip()
    if not body.startswith(header):
        return body
    return body[len(header):].strip().removesuffix(guidance.strip()).strip()


def wake_digest(text: str) -> str:
    """Identity of a wake in its ``origin_woken`` rows; the same for its text and its held part."""
    return _digest(wake_part(text))


def _reduced(part: str, bare: bool) -> str:
    """*part* without handoffs and reasons (all after a line's first " — "): titles and states only."""
    lines = part.splitlines()[:2] if bare else part.splitlines()
    return "\n".join(line.split(" — ", 1)[0] for line in lines)


def merged_text(entry: dict) -> str:
    from hermes_time import now
    current = now()
    since = datetime.fromtimestamp(entry["since"], tz=current.tzinfo)
    clock = since.strftime("%H:%M" if since.date() == current.date() else "%Y-%m-%d %H:%M")
    more = [t("gateway.kanban.origin.more", count=entry["dropped"])] if entry.get("dropped") else []
    parts, note = entry["parts"], [t("gateway.kanban.origin.held_note", time=clock)]
    if entry.get("refused"):  # the note blames an outage
        parts, note = [_reduced(part, _digest(part) in entry.get("bare", ())) for part in parts], []
    return "\n\n".join([
        t("gateway.kanban.origin.header"), *parts, *more, *note, t("gateway.kanban.origin.guidance")])


def _add_part(entry: dict, text: str, diagnostic: bool) -> None:
    part = wake_part(text)
    entry["diagnostic"] = bool(entry.get("diagnostic", True) and diagnostic)
    if part in entry["parts"]:
        return
    entry["parts"].append(part)
    if part == text.strip():
        entry.setdefault("bare", []).append(_digest(part))
    while len(entry["parts"]) > MAX_PARTS:
        entry.setdefault("dropped_wakes", []).append(_digest(entry["parts"].pop(0)))
        entry["dropped"] = entry.get("dropped", 0) + 1
        if entry["inflight"] and entry["inflight"]["parts"]:
            entry["inflight"]["parts"] -= 1


def _read_state() -> dict:
    return json.loads(_with_db(lambda db: db.get_meta(STATE_KEY)) or "{}")


def _write_state(state: dict) -> None:
    _with_db(lambda db: db.set_meta(STATE_KEY, json.dumps(state, ensure_ascii=False)))


def _with_db(op: Callable[[Any], Any]) -> Any:
    from hermes_constants import get_process_hermes_home
    from hermes_state_registry import acquire, release_or_close
    db = acquire(get_process_hermes_home() / "state.db")
    try:
        return op(db)
    finally:
        release_or_close(db)


class WakeHold:
    """Held wakes of one gateway, keyed by session key. ``clock`` is wall time (it survives restarts)."""

    def __init__(self, clock: Callable[[], float] = time.time) -> None:
        self.clock = clock
        self._lock = asyncio.Lock()
        self._state: Optional[dict] = None  # None: not read yet

    async def _update(self, change: Callable[[dict], Any]) -> Any:
        """Apply *change* to a copy, store it, then publish it. A falsy result means "no change"."""
        async with self._lock:
            if self._state is None:
                self._state = await asyncio.to_thread(_read_state)
            state = copy.deepcopy(self._state)
            outcome = change(state)
            if outcome:
                await asyncio.to_thread(_write_state, state)
                self._state = state
            return outcome

    async def entries(self) -> dict:
        await self._update(lambda state: False)
        return copy.deepcopy(self._state or {})

    async def absorb(self, key: str, text: str, *, diagnostic: bool = False) -> bool:
        """Add a new wake to the route's held entry. False: nothing is held, start its turn."""
        def change(state: dict) -> bool:
            if key not in state:
                return False
            _add_part(state[key], text, diagnostic)
            return True
        return await self._update(change)

    async def hold(self, key: str, source: Any, text: str, error: str, *, diagnostic: bool = False,
                   refused: bool = False) -> None:
        """Keep a wake whose turn failed on the provider. *refused*: the next tick sends it reduced."""
        now = self.clock()

        def change(state: dict) -> bool:
            entry = state.setdefault(key, {
                "source": source.to_dict(), "parts": [], "since": now, "attempts": 0,
                "next_try": now + FIRST_RETRY_SECONDS, "inflight": None, "routed": False, "dropped": 0})
            entry["attempts"] += 1
            entry["last_error"] = error
            if entry["inflight"] and entry["inflight"]["digest"] == _digest(text):
                entry["inflight"] = None  # our own retry: its parts are still in the entry
            else:
                _add_part(entry, text, diagnostic)
            if refused:
                entry["refused"] = True
                if not entry["inflight"]:  # else another wake's retry is still out: it books first
                    entry["next_try"] = now
                else:
                    entry["inflight"]["refused_since"] = True
            return True
        await self._update(change)
        logger.warning("kanban wake held for %s after a provider failure: %s", key, error[:200])

    async def refused_again(self, key: str, text: str) -> list[str]:
        """Digests of the wakes in *text* when it is the reduced retry in flight, else none."""
        entry = (await self.entries()).get(key) or {}
        inflight = entry.get("inflight") or {}
        if not inflight.get("reduced") or inflight["digest"] != _digest(text):
            return []
        return [_digest(part) for part in entry["parts"][:inflight["parts"]]] + entry.get("dropped_wakes", [])

    async def answered(self, key: str, text: Optional[str], *, ok: bool) -> None:
        """A turn on *key* got its reply out. *text*: the wake's text, None for any other turn."""
        if not self._state or key not in self._state:
            return  # the notifier's first tick reads the store, so ordinary turns never do
        now = self.clock()

        def change(state: dict) -> bool:
            entry = state.get(key)
            if entry is None:
                return False
            inflight = entry["inflight"]
            if inflight and text is not None and inflight["digest"] == _digest(text):
                del entry["parts"][:inflight["parts"]]
                if not entry["parts"]:
                    del state[key]
                    return True
                entry.update(inflight=None, dropped=0, since=now, attempts=0, routed=False, next_try=now)
                if not inflight.get("refused_since"):
                    entry.pop("refused", None)
                entry.pop("dropped_wakes", None)
                return True
            if not ok or inflight:
                return False
            entry["next_try"] = now
            return True
        await self._update(change)

    async def start_retry(self, key: str) -> Optional[tuple[str, bool]]:
        """Mark everything held for *key* as in flight and return ``(text, diagnostic)``. ``next_try``
        moves on first, so a restart mid-turn sends it again instead of losing it."""
        now = self.clock()

        def change(state: dict) -> Optional[tuple[str, bool]]:
            entry = state.get(key)
            if entry is None or entry["next_try"] > now:
                return None
            text = merged_text(entry)
            entry["inflight"] = {"digest": _digest(text), "parts": len(entry["parts"])}
            if entry.get("refused"):
                entry["inflight"]["reduced"] = True
            entry["next_try"] = now + RETRY_SECONDS
            return text, bool(entry.get("diagnostic"))
        return await self._update(change)

    async def retry_refused(self, key: str, text: str, delay: float = REFUSED_RETRY_SECONDS) -> None:
        """The retry *text* never started a turn, or its cards could not be handed back: keep the entry
        and try again after *delay* seconds."""
        def change(state: dict) -> bool:
            entry = state.get(key)
            if entry is None or not entry["inflight"] or entry["inflight"]["digest"] != _digest(text):
                return False
            entry.update(inflight=None, next_try=self.clock() + delay)
            return True
        await self._update(change)

    async def postpone(self, key: str) -> None:
        """The retry broke before ``start_retry`` moved ``next_try``: move it, or every tick repeats it."""
        now = self.clock()

        def change(state: dict) -> bool:
            entry = state.get(key)
            if entry is None or entry["next_try"] > now:
                return False
            entry["next_try"] = now + RETRY_SECONDS
            return True
        await self._update(change)

    async def claim_escalation(self, key: str) -> bool:
        def change(state: dict) -> bool:
            entry = state.get(key)
            if entry is None or entry["routed"] or self.clock() - entry["since"] < ESCALATE_SECONDS:
                return False
            entry["routed"] = True
            return True
        return await self._update(change)


def wake_hold(runner: Any) -> WakeHold:
    hold = getattr(runner, "_kanban_wake_hold", None)
    if not isinstance(hold, WakeHold):
        hold = runner._kanban_wake_hold = WakeHold()
    return hold


# -- turn side --

async def settle_turn(runner: Any, event: Any, source: Any, result: Any, session_id: str = "") -> bool:
    """Book one finished turn; True when it was a board wake that is now held or handed back, so
    nothing is sent. *session_id*: the turn's rows are written, take them out of the live history.

    Called for the turn that opened a chain and for every queued follow-up. A result carrying
    ``queued_terminal_inbound_id`` belongs to a later queued message, whose own call booked it."""
    if not isinstance(result, dict) or "queued_terminal_inbound_id" in result:
        return False
    if _SETTLED not in result:
        result[_SETTLED] = "held" if await _book_turn(runner, event, source, result) else "done"
    held = result[_SETTLED] == "held"
    if held and session_id and await _retire_turn(runner, event, source, session_id, result):
        # A message queued behind the wake runs on these messages.
        result["messages"] = _before_wake(result.get("messages") or [], event.text)
    return held


async def _book_turn(runner: Any, event: Any, source: Any, result: dict) -> bool:
    wake = is_board_wake(event)
    refused = _failure_reason(result) == REFUSAL_REASON
    if wake and (refused or provider_failure(result)):
        return await _hold_event(
            runner, event, source, result.get("error") or result.get("final_response"), refused=refused)
    if not result.get("interrupted"):
        try:
            await wake_hold(runner).answered(
                runner._session_key_for_source(source), event.text if wake else None, ok=not result.get("failed"))
        except Exception:
            logger.warning("kanban wake hold: could not book a finished turn", exc_info=True)
    return False


async def hold_exception(runner: Any, event: Any, source: Any, exc: BaseException, session_id: str = "") -> bool:
    """``settle_turn`` for a turn that raised. Only errors carrying an HTTP status are the provider's."""
    if (getattr(exc, "status_code", None) is None or getattr(exc, "_from_queued_turn", False)
            or not is_board_wake(event)):
        return False
    held = await _hold_event(runner, event, source, exc)
    if held and session_id:
        await _retire_turn(runner, event, source, session_id)
    return held


async def hold_queued_exception(runner: Any, event: Any, source: Any, exc: BaseException) -> bool:
    """``hold_exception`` for a queued follow-up. An exception not held is marked, so the turn that
    opened the chain does not take the follow-up's failure for its own and silence it."""
    if await hold_exception(runner, event, source, exc):
        return True
    exc._from_queued_turn = True  # type: ignore[attr-defined]
    return False


async def end_chain(runner: Any, session_id: str, result: Any, notice: str, event: Any, source: Any,
                    wake_result: Any = None) -> Any:
    """A queued wake (*event*, *wake_result*) was held: close its transcript row, so no later turn
    answers it, take it out of the live history, and hand back the turn before it. That turn's reply
    went out before the wake ran; a failed one is otherwise re-sent."""
    try:
        await runner._hmwa_close_failed_turn(session_id, notice)
    except Exception:
        logger.warning("kanban wake hold: could not close the held wake's transcript", exc_info=True)
    await _retire_turn(runner, event, source, session_id, wake_result)
    if isinstance(result, dict) and result.get("already_sent"):
        result["queued_reply_delivered"] = True
    return result


def _before_wake(messages: list, text: str) -> list:
    """*messages* up to the last user message that carries the wake *text*."""
    for i in range(len(messages) - 1, -1, -1):
        content = messages[i].get("content")
        if messages[i].get("role") == "user" and isinstance(content, str) and text.strip() in content:
            return messages[:i]
    return messages


async def _retire_turn(runner: Any, event: Any, source: Any, session_id: str, result: Any = None) -> bool:
    """Take a held or refused wake's rows out of the live history (kept, inactive). True: some went."""
    try:
        retired = await runner.async_session_store.retire_wake_turn(
            session_id, platform_message_id=str(event.message_id or ""), text=event.text,
            refused=_failure_reason(result) == REFUSAL_REASON)
        if retired:
            # The cached agent still has them in memory; a queued message may still hold its turn slot.
            runner._evict_cached_agent(runner._session_key_for_source(source), release_after_turn=True)
        return bool(retired)
    except Exception:
        logger.warning("kanban wake hold: could not take a failed wake out of the history", exc_info=True)
        return False


async def _hold_event(runner: Any, event: Any, source: Any, error: Any, *, refused: bool = False) -> bool:
    from gateway.run import _redact_gateway_user_facing_secrets
    try:
        hold, key = wake_hold(runner), runner._session_key_for_source(source)
        if refused:
            error = _REFUSED_ONCE  # stored and maybe routed after 24 h: never the provider's text
            if wakes := await hold.refused_again(key, event.text):
                await _hand_back(hold, key, event.text, wakes)
                return True
        await hold.hold(
            key, source, event.text,
            _redact_gateway_user_facing_secrets(str(error or "unknown provider error"))[:500],
            diagnostic=(event.metadata or {}).get("notification_category") == "diagnostic", refused=refused)
        return True
    except Exception:
        logger.warning("kanban wake hold: could not store a failed wake; its error is sent", exc_info=True)
        return False


def _retract_wakes(digests: list[str]) -> bool:
    """Sync (runs in to_thread): ``retract_origin_woken`` on every board, as an entry does not record
    which board its wakes came from. False: at least one board failed. Raises when the boards cannot be
    listed: ``_board_slugs`` would fall back to the default board and hide the ones not visited."""
    from hermes_cli import kanban_db as _kb
    from hermes_cli import kanban_db_connect as _kbc
    from hermes_cli import kanban_db_notify as _kbn
    done = True
    with _kb.pin_first_board_resolution():
        for board in _kb.list_boards(include_archived=False):
            slug = board.get("slug") or _kb.DEFAULT_BOARD
            try:
                conn = _kbc.connect(board=slug)
                try:
                    _kbn.retract_origin_woken(conn, digests)
                finally:
                    conn.close()
            except Exception:
                logger.warning("kanban wake hold: could not hand cards of board %s back", slug, exc_info=True)
                done = False
    return done


async def _hand_back(hold: WakeHold, key: str, text: str, wakes: list[str]) -> None:
    """The reduced retry was refused too: its cards count as untold again and the entry lets them go.
    The rows change first: a crash in between repeats the retry instead of losing the cards. So does a
    board that could not be written; retracting again is harmless for the boards that worked."""
    from gateway.kanban_watchers_common import _to_thread_process_service
    try:
        retracted = await _to_thread_process_service(_retract_wakes, wakes)
    except Exception:
        logger.warning("kanban wake hold: could not hand the cards of %s back", key, exc_info=True)
        retracted = False
    if not retracted:
        logger.warning("kanban wake for %s refused twice, but its cards are not back in the brief; keeping it", key)
        try:
            await hold.retry_refused(key, text, RETRY_SECONDS)
        except Exception:  # ``start_retry`` already moved ``next_try``
            logger.warning("kanban wake hold: could not book the failed hand-back of %s", key, exc_info=True)
        return
    logger.warning("kanban wake for %s refused twice; its cards go back to the brief", key)
    try:
        await hold.answered(key, text, ok=False)
    except Exception:
        logger.warning("kanban wake hold: could not drop the refused wake of %s; it is retried", key, exc_info=True)
        return
    try:
        routed = await _route_failure(_REFUSED_TWICE)
    except Exception:
        logger.warning("kanban wake hold: the failure route broke on the refused wake of %s", key, exc_info=True)
        return
    if routed is None:
        logger.warning("kanban wake hold: no failure route took the refused wake of %s", key)


# -- notifier side --

async def retry_held_wakes(runner: Any) -> None:
    """End of a notifier tick: escalate entries held for 24 h, then send the due ones. Never raises."""
    hold = wake_hold(runner)
    try:
        entries = await hold.entries()
    except Exception:
        logger.warning("kanban wake hold: could not read the held wakes", exc_info=True)
        return
    for key, entry in entries.items():
        try:
            await _retry_entry(runner, hold, key, entry)
        except Exception:
            logger.warning("kanban wake hold: retry for %s failed; keeping it", key, exc_info=True)
            try:
                await hold.postpone(key)
            except Exception:
                logger.warning("kanban wake hold: could not move the next retry for %s", key, exc_info=True)


async def _retry_entry(runner: Any, hold: WakeHold, key: str, entry: dict) -> None:
    now = hold.clock()
    if entry["next_try"] > now:
        return
    # First, and on its own: the lookups below can fail for good (platform removed, profile not served).
    if not entry["routed"] and now - entry["since"] >= ESCALATE_SECONDS:
        await _escalate(hold, key, entry)
    # A running turn answers first. An earlier retry may also still be queued behind it.
    if key in (getattr(runner, "_running_agents", None) or {}):
        return
    from gateway.kanban_watchers_notifier import _adapter_for_subscription
    from gateway.run import _async_profile_runtime_scope
    from gateway.session import SessionSource
    from gateway.wake import WakeNotAccepted, deliver_wake
    source = SessionSource.from_dict(entry["source"])
    async with _async_profile_runtime_scope(runner._resolve_profile_home_for_source(source)):
        sub = {**entry["source"], "delivery_metadata": entry["source"]}
        adapter = await asyncio.to_thread(
            _adapter_for_subscription, runner, source.platform, sub, source.profile or None)
        if adapter is None:
            return  # disconnected: still due, the next tick looks again
        started = await hold.start_retry(key)
        if started is None:
            return
        text, diagnostic = started
        source._transport_adapter_ref = weakref.ref(adapter)
        try:
            await deliver_wake(adapter, text=text, source=source,
                               notification_category="diagnostic" if diagnostic else "result")
        except WakeNotAccepted as exc:
            logger.info("kanban wake hold: retry for %s not accepted yet: %s", key, exc)
            await hold.retry_refused(key, text)


async def _escalate(hold: WakeHold, key: str, entry: dict) -> None:
    """Report an entry that has been stuck for 24 h, once."""
    if not await hold.claim_escalation(key):
        return
    text = entry.get("last_error") or "unknown provider error"
    if await _route_failure(text) is None:
        logger.warning("kanban wake hold: updates for %s held for 24 h and no failure route took them: %s",
                       key, text)


async def _route_failure(text: str) -> Any:
    """Hand *text* to the failure router of the gateway's own home, where the entries are stored."""
    from cron import failure_route
    from gateway.run import _async_profile_runtime_scope
    from gateway.warning_notifications import effective_user_config
    from hermes_constants import get_process_hermes_home
    payload = {"source": "gateway", "job_id": "kanban-wake", "job_name": "Kanban chat updates",
               "text": text}
    async with _async_profile_runtime_scope(get_process_hermes_home()):
        return await asyncio.to_thread(failure_route.route_event, payload, effective_user_config())
