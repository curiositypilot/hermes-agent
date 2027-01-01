"""Dispatcher half of the fork's card layer: tier routing, its holds, and the worker's route.

``kanban_db_dispatch`` calls in here with one line per seam; the decisions themselves are
``kanban_routing`` and ``kanban_provider_outage``. Board modules are late-imported (cycle).
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from typing import TYPE_CHECKING, Any, Iterable, Optional

from hermes_cli import kanban_routing
from hermes_cli.kanban_provider_outage import Outage, provider_outages, release_outage_blocks
from hermes_cli.kanban_routing import (
    RouteDecision, RoutingContext, apply_route, is_queue_hold, resolve_profile_home,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from hermes_cli.kanban_db import Task
    from hermes_cli.kanban_db_dispatch import DispatchResult

# RouteDecision.source -> guard reason of a route that holds the card (no failure counted).
ROUTING_HOLD_REASONS = {"exhausted": "tier_exhausted", "quota_held": "quota_hold", "upkeep_held": "upkeep_hold"}

# Kinds that do not end a hold streak. An unknown future kind is absent on purpose: an
# allowlist fails safe (an extra row, never a missing hold).
_HOLD_STREAK_NOISE = ("commented", "heartbeat", "linked", "unlinked", "attached", "edited", "terminal_worker_reaped")


def json_payload(text: Any) -> dict:
    try:
        value = json.loads(text or "{}")
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def last_streak_event(conn: sqlite3.Connection, task_id: str) -> tuple[Optional[str], dict]:
    """``(kind, payload)`` of the newest event on the card outside ``_HOLD_STREAK_NOISE``."""
    row = conn.execute(
        "SELECT kind, payload FROM task_events WHERE task_id = ? "
        f"AND kind NOT IN ({','.join('?' * len(_HOLD_STREAK_NOISE))}) ORDER BY id DESC LIMIT 1",
        (task_id, *_HOLD_STREAK_NOISE)).fetchone()
    return (None, {}) if row is None else (row["kind"], json_payload(row["payload"]))


def tick_routing(conn: sqlite3.Connection, *, dry_run: bool) -> Optional[RoutingContext]:
    """This tick's routing context, or None when ``kanban.routing`` is off or unreadable
    (re-read every tick, so edits apply live). Also frees cards an ended outage blocked."""
    from hermes_cli import kanban_db as _kb

    try:
        cfg = kanban_routing.load_routing_config()
    except Exception:  # health: allow BLE001 -- a broken routing config must not stop dispatch
        _kb._log.warning("kanban routing: config unreadable; routing off this tick", exc_info=True)
        return None
    if not cfg.enabled:
        return None
    ctx = RoutingContext(conn, cfg)
    ctx.in_flight()  # snapshot before this tick's spawns: ``note_spawn`` adds those
    if not dry_run:
        release_outage_blocks(conn, ctx.outages())
    return ctx


def crash_outages(conn: sqlite3.Connection, crash_details: list) -> dict[str, Outage]:
    """Open provider outages when this sweep holds a terminal provider error, else none."""
    if any(dead.terminal_provider for _tid, _pid, _claimer, dead in crash_details):
        return provider_outages(conn, time.time())
    return {}


def _limited_model(conn: sqlite3.Connection, task_id: str) -> Optional[tuple[str, str]]:
    """``(provider, model)`` the latest run used when it exited ``rate_limited`` (``("", "")`` =
    not routed); None when that run was not a rate-limit requeue."""
    run = conn.execute(
        "SELECT id, outcome FROM task_runs WHERE task_id = ? AND ended_at IS NOT NULL "
        "ORDER BY ended_at DESC, id DESC LIMIT 1", (task_id,)).fetchone()
    if run is None or run["outcome"] != "rate_limited":
        return None
    event = conn.execute(
        "SELECT payload FROM task_events WHERE run_id = ? AND kind = 'routed' ORDER BY id DESC LIMIT 1",
        (run["id"],)).fetchone()
    payload = json_payload(event["payload"]) if event is not None else {}
    return str(payload.get("provider") or ""), str(payload.get("model") or "")


def route_card(
    conn: sqlite3.Connection, routing: Optional[RoutingContext], task_id: str, assignee: Optional[str],
    lane: str, guard_reason: Optional[str],
) -> tuple[Optional[str], Optional[RouteDecision]]:
    """``(guard reason, route)`` of one lane row. *guard_reason* is the board's own respawn guard:
    its rate-limit cooldown is lifted when the route leaves the limited model, and a route that
    found no allowed candidate holds the card."""
    from hermes_cli import kanban_db as _kb

    task = _kb.get_task(conn, task_id) if routing is not None else None
    if routing is None or task is None:
        return guard_reason, None
    route = routing.decide_for_lane(task, lane, resolve_profile_home(assignee))
    if route is None:
        return guard_reason, None
    if guard_reason == "rate_limit_cooldown" and route.applies_model and route.candidate is not None:
        limited = _limited_model(conn, task_id)
        if limited is not None and limited != (route.candidate.provider or "", route.candidate.model):
            guard_reason = None
    return guard_reason or ROUTING_HOLD_REASONS.get(route.source), route


def record_hold(
    conn: sqlite3.Connection, result: DispatchResult, task_id: str, reason: str,
    route: Optional[RouteDecision], *, dry_run: bool,
) -> bool:
    """True when *reason* is a routing hold: listed on ``result`` and written as ``routing_held``
    once per streak (a changed reason, note, tier or ``retry_at`` is a new row), not once a tick."""
    from hermes_cli import kanban_db as _kb

    if route is None or reason not in ROUTING_HOLD_REASONS.values():
        return False
    retry_at = int(route.retry_at) if route.retry_at else None
    held = {"quota_hold": result.quota_held, "upkeep_hold": result.upkeep_held}.get(reason)
    if held is not None:
        held.append((task_id, route.note or "", retry_at))
    if dry_run:
        return True
    payload: dict[str, Any] = {"reason": reason}
    payload.update({k: v for k, v in route.event_payload().items()
                    if k in ("lane", "requested_tier", "skipped", "note")})
    if retry_at:
        payload["retry_at"] = retry_at
    try:
        with _kb.write_txn(conn):
            kind, prev = last_streak_event(conn, task_id)
            if kind != "routing_held" or any(
                    prev.get(k) != payload.get(k) for k in ("reason", "note", "requested_tier", "retry_at")):
                _kb._append_event(conn, task_id, "routing_held", payload)
    except sqlite3.Error:  # the hold stands without its row; a busy board must not end the tick
        logger.warning("could not record the routing hold of %s", task_id, exc_info=True)
    return True


def note_spawn(routing: Optional[RoutingContext], route: Optional[RouteDecision], task_id: str) -> None:
    """Count this tick's routed spawn against its provider's in-flight cap."""
    if routing is not None and route is not None and route.candidate is not None:
        routing.note_spawn(route.candidate.provider, task_id)


def note_preview(result: DispatchResult, route: Optional[RouteDecision], task_id: str) -> None:
    """List a dry-run spawn's route; a real spawn is listed by ``take_route``."""
    if route is not None:
        result.routed.append((task_id, route.label()))


def take_route(
    conn: sqlite3.Connection, result: DispatchResult, claimed: Task, route: Optional[RouteDecision],
) -> None:
    """Put the route on the claimed in-memory card and record it as the run's ``routed`` event.
    Never stored on the card, so a retry routes afresh; the gateway that runs the worker reads the
    event (``kanban_routing.replay_recorded_route``). ``route=None`` still marks a card pin."""
    from hermes_cli import kanban_db as _kb

    apply_route(claimed, route)
    if route is None:
        return
    with _kb.write_txn(conn):
        _kb._append_event(conn, claimed.id, "routed", route.event_payload(), run_id=claimed.current_run_id)
    result.routed.append((claimed.id, route.label()))


def record_provider_fallback(
    conn: sqlite3.Connection,
    task_id: str,
    *,
    run_id: int,
    payload: dict,
) -> bool:
    """Append a run-scoped ``provider_fallback`` event while ``run_id`` is still
    ``task_id``'s current run. The router's cooldown reads it
    (``kanban_routing.RoutingContext.recently_rate_limited``): an in-process
    fallback ends the run as a success, so the run outcome never shows the 429.

    False when the run is no longer current or the board is write-fenced for
    this process (a delegate_task child: ``write_txn`` raises PermissionError).
    """
    from hermes_cli import kanban_db as _kb

    try:
        with _kb.write_txn(conn):
            row = conn.execute(
                "SELECT 1 FROM tasks WHERE id = ? AND current_run_id = ?", (task_id, int(run_id)),
            ).fetchone()
            if row is None:
                return False
            _kb._append_event(conn, task_id, "provider_fallback", payload, run_id=int(run_id))
    except PermissionError:
        return False
    return True


def worker_env(task: Task) -> dict[str, str]:
    """Route facts for the worker's env. Call inside the assignee's profile scope: the data
    policy is the assignee's. An unreadable policy leaves the class out: the worker's owner then
    resolves it from the card, and refuses the run while it still cannot (never unrestricted)."""
    from agent.provider_policy import PolicyUnavailable, resolve_data_class

    env = {}
    try:
        env["HERMES_DATA_CLASS"] = resolve_data_class(task)
    except PolicyUnavailable:
        logger.warning("data policy of %s unreadable; left to the worker's owner", task.id, exc_info=True)
    if getattr(task, "route_pinned", False):
        env["HERMES_KANBAN_PINNED"] = "1"
    return env


def held_ids(results: Iterable[Optional[DispatchResult]]) -> frozenset[str]:
    """Cards held at the quota gate or behind priority work with a retry time still ahead: the
    "dispatcher stuck" probes skip them. A hold without one still warns (stale quota data)."""
    now = time.time()
    return frozenset(
        task_id for res in results if res is not None
        for task_id, _note, retry_at in (*res.quota_held, *res.upkeep_held) if retry_at is not None and retry_at > now)


def deliberate_hold_until(
    events: Iterable[tuple[str, int, dict]], last_ready_ts: int, queued_seconds: float,
) -> Optional[float]:
    """When the routing hold the card is in should have ended, else None. *events* are
    ``(kind, created_at, payload)``, oldest first. An in-flight-cap hold has no end time (the slot
    frees when a run ends), so it counts for *queued_seconds* from its own row."""
    for kind, created_at, payload in reversed(list(events)):
        if kind in _HOLD_STREAK_NOISE:
            continue
        if kind != "routing_held" or created_at < last_ready_ts:
            return None
        retry_at = payload.get("retry_at")
        if isinstance(retry_at, int):
            return retry_at
        return created_at + queued_seconds if is_queue_hold(payload) else None
    return None
