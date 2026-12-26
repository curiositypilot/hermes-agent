"""Hold streaks: a held card's hold event is written once per streak, not once per tick.

The dispatcher re-checks a held ready/review card every tick. Writing its hold event each
time buried the card's real events under one row per minute (~1440 a day, intake t_6190ed34).
A streak lasts while the newest event outside :data:`_HOLD_STREAK_NOISE` is the same hold.

Split out of ``hermes_cli.kanban_db_dispatch``; ``kanban_db`` is late-imported (cycle).
"""

from __future__ import annotations

import sqlite3
import time
from typing import TYPE_CHECKING, Any, Iterable, Optional

if TYPE_CHECKING:
    from hermes_cli.kanban_db_dispatch import DispatchResult
    from hermes_cli.kanban_routing import RouteDecision

# Kinds that do not end a hold streak. An unknown future kind is absent on
# purpose: an allowlist fails safe (an extra row, never a missing hold).
_HOLD_STREAK_NOISE = frozenset({
    "commented", "heartbeat", "linked", "unlinked", "attached", "edited",
    "terminal_worker_reaped",
    # Origin push bookkeeping (stall detector, notifier): a stall must not end the hold it reports.
    "origin_stalled", "origin_woken", "origin_unheard",
})

# RouteDecision.source -> guard reason for routes that hold the card (no
# failure counted; one ``routing_held`` event per hold streak).
# Streak ignores noise events; a changed reason, note or requested_tier writes a new hold.
_ROUTING_HOLD_REASONS = {"exhausted": "tier_exhausted", "quota_held": "quota_hold", "upkeep_held": "upkeep_hold"}


def _last_streak_event(conn: sqlite3.Connection, task_id: str) -> tuple[Optional[str], dict]:
    """``(kind, payload)`` of the newest event on the card outside ``_HOLD_STREAK_NOISE``."""
    from hermes_cli import kanban_db as _kb

    noise = tuple(sorted(_HOLD_STREAK_NOISE))
    last = conn.execute(
        "SELECT kind, payload FROM task_events "
        f"WHERE task_id = ? AND kind NOT IN ({','.join('?' * len(noise))}) ORDER BY id DESC LIMIT 1",
        (task_id, *noise),
    ).fetchone()
    return (None, {}) if last is None else (last["kind"], _kb._json_dict(last["payload"]))


def _record_respawn_guard(conn: sqlite3.Connection, task_id: str, reason: str) -> None:
    """``respawn_guarded`` once per streak (same reason; noise events ignored), so ``tail``
    shows why the card looks stuck without a row per tick. Read and append share one
    transaction: two dispatchers on a shared board cannot both open the streak."""
    from hermes_cli import kanban_db as _kb

    try:
        with _kb.write_txn(conn):
            kind, prev = _last_streak_event(conn, task_id)
            if kind != "respawn_guarded" or prev.get("reason") != reason:
                _kb._append_event(conn, task_id, "respawn_guarded", {"reason": reason})
    except sqlite3.Error:
        _kb._log.debug("kanban dispatch: could not record guard for %s", task_id, exc_info=True)


def _record_routing_hold(
    conn: sqlite3.Connection, task_id: str, route: Optional[RouteDecision],
    reason: str = "tier_exhausted",
) -> None:
    """``routing_held`` once per streak: same reason, note, tier and retry_at; noise events
    ignored. A changed ``retry_at`` is a new row: ``stranded_in_ready`` muting reads the newest
    one, so a stale earlier value would unmute while the card is still benched (t_d2cb1f25)."""
    from hermes_cli import kanban_db as _kb

    try:
        payload: dict[str, Any] = {"reason": reason}
        if route is not None:
            payload.update({k: v for k, v in route.event_payload().items()
                            if k in ("lane", "requested_tier", "skipped", "note")})
            if route.retry_at:
                payload["retry_at"] = int(route.retry_at)
        kind, prev = _last_streak_event(conn, task_id)
        if kind == "routing_held" and all(
            prev.get(k) == payload.get(k) for k in ("reason", "note", "requested_tier", "retry_at")
        ):
            return
        with _kb.write_txn(conn):
            _kb._append_event(conn, task_id, "routing_held", payload)
    except sqlite3.Error:
        _kb._log.debug("kanban routing: could not record hold for %s", task_id, exc_info=True)


def _record_guard(conn: sqlite3.Connection, result: DispatchResult, task_id: str, reason: str,
                  route: Optional[RouteDecision], *, dry_run: bool) -> None:
    """A row the tick skipped for *reason*: on ``result``, and (not on a dry run) as an event so
    ``hermes kanban tail`` shows why the task looks stuck, once per streak."""
    result.respawn_guarded.append((task_id, reason))
    held = {"quota_hold": result.quota_held, "upkeep_hold": result.upkeep_held}.get(reason)
    if held is not None and route is not None:
        held.append((task_id, route.note or "", int(route.retry_at) if route.retry_at else None))
    if dry_run:
        return
    if reason in _ROUTING_HOLD_REASONS.values():
        _record_routing_hold(conn, task_id, route, reason)
    else:
        _record_respawn_guard(conn, task_id, reason)


def _held_back(conn: sqlite3.Connection, result: DispatchResult, task_id: str, guard_reason: Optional[str],
               route: Optional[RouteDecision], *, dry_run: bool) -> bool:
    """True when the row must not be claimed this tick: a respawn/routing guard, or a card that would
    run on the host without the host's approval (a sandboxed worker can write the board with SQL)."""
    from hermes_cli.kanban_host_seal import hold_unsealed

    if guard_reason is not None:
        _record_guard(conn, result, task_id, guard_reason, route, dry_run=dry_run)
        return True
    if hold_unsealed(conn, task_id, dry_run=dry_run) is None:
        return False
    if dry_run:
        result.respawn_guarded.append((task_id, "host_seal_missing"))
    else:
        result.auto_blocked.append(task_id)
    return True


def describe_suppression(results: Iterable[Optional[DispatchResult]]) -> str:
    """One line naming why the tick(s) held ready work back, or ``""``.

    ``active_pr (1), rate_limited (1), memory_pressure (critical)``: respawn-guard
    reasons counted per task plus tick-level holds, for the "dispatcher stuck"
    warnings of the CLI daemon and embedded gateway dispatcher (#111910). Never
    ``reason=value``: the log redactor reads ``<word>_auth=<v>`` as a secret, so
    ``blocker_auth=1,`` reached the log as ``blocker_auth=***``.
    """
    counts: dict[str, int] = {}
    pressure: Optional[str] = None
    for res in results:
        if res is None:
            continue
        for _task_id, reason in res.respawn_guarded:
            counts[reason] = counts.get(reason, 0) + 1
        if res.rate_limited:
            counts["rate_limited"] = counts.get("rate_limited", 0) + len(res.rate_limited)
        if res.skipped_locked:
            counts["skipped_locked"] = counts.get("skipped_locked", 0) + 1
        if res.memory_pressure:
            pressure = res.memory_pressure
    parts = [f"{k} ({v})" for k, v in sorted(counts.items())]
    if pressure:
        parts.append(f"memory_pressure ({pressure})")
    return ", ".join(parts)


def quota_held_ids(results: Iterable[Optional[DispatchResult]], now: Optional[int] = None) -> frozenset[str]:
    """Ids the tick(s) held at the quota gate or behind queued priority 2+ work
    (``upkeep_held``) with a retry time still ahead.

    The "dispatcher stuck" probes skip these: a deliberate hold is not a
    dispatcher that fails to spawn (intake t_7933f77e). A hold with no
    ``retry_at``, or one already passed, is not exempt: stale quota data must
    still warn. ``tier_exhausted`` and cooldowns do not count.
    """
    now = int(time.time()) if now is None else now
    return frozenset(
        task_id
        for res in results if res is not None
        for task_id, _why, retry_at in (*res.quota_held, *res.upkeep_held)
        if isinstance(retry_at, int) and retry_at > now
    )
