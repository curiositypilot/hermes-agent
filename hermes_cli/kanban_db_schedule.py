"""Dated ``scheduled`` cards: when a parked card wakes, and what it wakes into.

A card in ``scheduled`` carries an optional wake time (``tasks.scheduled_until``,
epoch seconds) and a wake mode (``tasks.scheduled_then``):

- ``start``: the card goes to ``ready`` (``todo`` while a parent is still open)
  and the dispatcher runs it like any other ready card.
- ``ask``: the card goes to a sticky ``blocked`` with a ``blocked`` event
  (``{"reason": ..., "woke_from": "scheduled"}``), so a human sees it. Ask-mode
  waits while a parent is open: there is nothing to decide yet.

Cards parked before the columns existed keep working: with no column value the
wake date is read from ``until YYYY-MM-DD`` in the latest ``scheduled`` event
reason, and a card with no date at all wakes in ask mode after
``kanban.schedule_recheck_days`` (default 7).

The dispatcher calls :func:`wake_due_scheduled` once per tick before promotion
and claiming, so a start-mode card can spawn on the tick it wakes.

Quota parks: in Anthropic quota mode ``open`` (spend-down, see
``kanban_routing``) the dispatcher also calls :func:`wake_quota_parks`, which
starts cards parked for the Anthropic week reset before their date
(:func:`waits_for_week_reset` reads the latest ``scheduled`` reason and the wake
date). They wake in ``start`` mode whatever their ``then``. Parks for the 5-hour
session or for another provider's quota wait for their date.

Unit waits: a card can also name the systemd user unit it waits for (``wait``
key of its latest ``scheduled`` event). :func:`wake_ended_units` starts it on the
first tick after that unit ends; the date stays as the fallback.

A sandboxed worker can rewrite the columns and the events with SQL. For a card that
runs on the host, every wake pass therefore takes the plan from the host's own
record (``kanban_host_seal``) when there is one: :func:`wake_plan`.
"""
from __future__ import annotations

import json
import logging
import re
import shutil
import sqlite3
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional

VALID_SCHEDULE_THEN = ("start", "ask")
DEFAULT_SCHEDULE_THEN = "ask"
DEFAULT_RECHECK_DAYS = 7
# Same pattern the out-of-tree orchestrator watch script used, so legacy reasons
# ("until 2026-10-04: check X") keep their date.
UNTIL_RE = re.compile(r"\buntil (\d{4}-\d{2}-\d{2})\b")
_UNTIL_FORMATS = ("%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M", "%Y-%m-%d")
_REASON_CAP = 500
QUOTA_PARK_RE = re.compile(r"\bquota\b", re.IGNORECASE)
QUOTA_PARK_SLACK_S = 86400  # a park dated up to a day after the reset still counts as waiting for it
QUOTA_PARK_EARLY_S = 12 * 3600  # ... and one dated up to 12 h before it ("until <reset day>" is midnight)
_SESSION_PARK_RE = re.compile(
    r"\bsession (?:quota|limit|window|reset|headroom)\b|\b5[- ]?h(?:ours?)?\b", re.IGNORECASE)
_WEEK_RE = re.compile(r"\bweek(?:ly)?\b", re.IGNORECASE)
_OTHER_PROVIDER_RE = re.compile(
    r"\b(?:gemini|google|antigravity|openai|codex|gpt|xai|grok|openrouter)\b", re.IGNORECASE)
_ANTHROPIC_RE = re.compile(r"\b(?:anthropic|claude)\b", re.IGNORECASE)
_UNIT_RE = re.compile(r"[A-Za-z0-9:_.@][A-Za-z0-9:_.@-]*")
_UNIT_SUFFIXES = (".service", ".scope")
_UNIT_ENDED_STATES = frozenset({"inactive", "failed"})
_UNIT_PROBE_TIMEOUT_S = 5


def parse_until(value) -> Optional[int]:
    """``YYYY-MM-DD`` (local midnight) or ``YYYY-MM-DDTHH:MM`` (local time) ->
    epoch seconds. Ints pass through; empty/None -> None; anything else raises."""
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return int(value)
    raw = str(value).strip()
    for fmt in _UNTIL_FORMATS:
        try:
            return int(time.mktime(datetime.strptime(raw, fmt).timetuple()))
        except ValueError:
            continue
    raise ValueError(f"until must be YYYY-MM-DD or YYYY-MM-DDTHH:MM, got {value!r}")


def normalize_then(value) -> Optional[str]:
    """``start`` | ``ask`` (case-insensitive); empty/None -> None; else raises."""
    raw = str(value or "").strip().lower()
    if not raw:
        return None
    if raw in VALID_SCHEDULE_THEN:
        return raw
    raise ValueError(f"then must be one of {', '.join(VALID_SCHEDULE_THEN)}, got {value!r}")


def until_from_reason(reason: Optional[str]) -> Optional[int]:
    """Epoch of local midnight for ``until YYYY-MM-DD`` in a free-text reason."""
    m = UNTIL_RE.search(reason or "")
    if not m:
        return None
    try:
        return parse_until(m.group(1))
    except ValueError:  # "until 2026-13-45": free text, not a date
        return None


def resolve_schedule(
    reason: Optional[str], until=None, then=None,
) -> tuple[Optional[int], Optional[str]]:
    """Validated ``(scheduled_until, scheduled_then)`` for a schedule request.

    No explicit ``until`` -> the reason's ``until YYYY-MM-DD`` (if any) becomes
    the stored date. A dated card defaults to ``ask`` (the legacy behaviour).
    ``start`` needs a date: an undated start would silently run a week later.
    """
    until_ts = parse_until(until)
    mode = normalize_then(then)
    if until_ts is None:
        until_ts = until_from_reason(reason)
    if until_ts is None:
        if mode == "start":
            raise ValueError("then=start needs a date (until YYYY-MM-DD[THH:MM])")
        return None, None
    return until_ts, mode or DEFAULT_SCHEDULE_THEN


def normalize_unit(name) -> str:
    """Systemd unit name; ``.service`` is added when it has no known suffix. Raises on anything else."""
    raw = str(name or "").strip()
    if not _UNIT_RE.fullmatch(raw):
        raise ValueError(f"wait_unit must be a systemd unit name, got {name!r}")
    return raw if raw.endswith(_UNIT_SUFFIXES) else f"{raw}.service"


def resolve_park(
    reason: Optional[str], until=None, then=None, wait_unit=None,
) -> tuple[Optional[int], Optional[str], Optional[str]]:
    """:func:`resolve_schedule` plus the unit to wait for: ``(until, then, unit)``.
    A unit wait resumes the work, so it is always ``start``, and it needs the fallback date."""
    if not wait_unit:
        return (*resolve_schedule(reason, until, then), None)
    unit = normalize_unit(wait_unit)
    if normalize_then(then) == "ask":
        raise ValueError("wait_unit resumes the work when the unit ends: use then=start, not ask")
    until_ts, _ = resolve_schedule(reason, until)
    if until_ts is None:
        raise ValueError("wait_unit needs a fallback date (until YYYY-MM-DD[THH:MM])")
    return until_ts, "start", unit


def park_payload(
    reason: Optional[str], until_ts: Optional[int], mode: Optional[str], unit: Optional[str], **extra: Any,
) -> dict[str, Any]:
    """Payload of a ``scheduled`` event; the latest one is the card's whole wake plan."""
    payload: dict[str, Any] = {"reason": reason, **extra}
    if until_ts is not None:
        payload.update(until=until_ts, then=mode)
    if unit:
        payload["wait"] = {"kind": "unit", "unit": unit}
    return payload


def format_until(ts: Optional[int]) -> str:
    """``YYYY-MM-DD`` at local midnight, else ``YYYY-MM-DD HH:MM``."""
    if not ts:
        return ""
    lt = time.localtime(ts)
    if lt.tm_hour == 0 and lt.tm_min == 0:
        return time.strftime("%Y-%m-%d", lt)
    return time.strftime("%Y-%m-%d %H:%M", lt)


def configured_recheck_days() -> int:
    """``kanban.schedule_recheck_days`` (default 7; ``0`` turns the undated
    recheck off; unreadable config fails open to the default)."""
    try:
        from hermes_cli.config import load_config
        raw = ((load_config() or {}).get("kanban") or {}).get("schedule_recheck_days")
        return max(0, int(raw)) if raw is not None else DEFAULT_RECHECK_DAYS
    except Exception:
        return DEFAULT_RECHECK_DAYS


@dataclass(frozen=True)
class Schedule:
    """Effective wake plan of one ``scheduled`` card."""

    task_id: str
    wake_at: Optional[int]  # epoch seconds; None = never (undated, recheck off)
    then: str               # start | ask
    source: str             # column | reason | undated
    reason: str             # latest ``scheduled`` event reason ("" when none)

    @property
    def label(self) -> str:
        if self.wake_at is None:
            return "undated"
        if self.source == "undated":
            return "undated, recheck"
        return f"due {format_until(self.wake_at)}"


def _latest_scheduled_event(conn: sqlite3.Connection, task_id: str) -> Optional[sqlite3.Row]:
    return conn.execute(
        "SELECT id, payload, created_at FROM task_events WHERE task_id = ? AND kind = 'scheduled' "
        "ORDER BY id DESC LIMIT 1", (task_id,),
    ).fetchone()


def _event_payload(ev: Optional[sqlite3.Row]) -> dict[str, Any]:
    if ev is None:
        return {}
    try:
        payload = json.loads(ev["payload"] or "{}")
    except (TypeError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _payload_unit(payload: dict[str, Any]) -> Optional[str]:
    """Unit named by the ``wait`` key of a park payload, else None."""
    wait = payload.get("wait")
    if not isinstance(wait, dict) or wait.get("kind") != "unit":
        return None
    return str(wait.get("unit") or "") or None


@dataclass(frozen=True)
class WakePlan:
    """What the parker of a ``scheduled`` card asked for."""

    reason: str
    until: Optional[int]
    then: Optional[str]
    unit: Optional[str]
    since: float  # when it was parked
    event_id: Optional[int] = None


def row_plan(
    conn: sqlite3.Connection, task_id: str, scheduled_until: Optional[int], scheduled_then: Optional[str],
) -> WakePlan:
    """Plan from the card's columns and its latest ``scheduled`` event."""
    ev = _latest_scheduled_event(conn, task_id)
    payload = _event_payload(ev)
    return WakePlan(
        str(payload.get("reason") or ""), scheduled_until, scheduled_then, _payload_unit(payload),
        ev["created_at"] if ev is not None else 0, ev["id"] if ev is not None else None)


def wake_plan(
    conn: sqlite3.Connection, task_id: str, scheduled_until: Optional[int], scheduled_then: Optional[str],
) -> WakePlan:
    """The host's record of the park when it has one, else :func:`row_plan`."""
    from hermes_cli.kanban_host_seal import read_hold

    hold = read_hold(conn, task_id)
    if hold is None or hold.get("kind") != "scheduled":
        return row_plan(conn, task_id, scheduled_until, scheduled_then)
    return WakePlan(str(hold.get("reason") or ""), hold.get("until"), hold.get("then"), _payload_unit(hold),
                    hold.get("at") or 0)


def schedule_for(
    conn: sqlite3.Connection, task_id: str, *,
    scheduled_until: Optional[int] = None, scheduled_then: Optional[str] = None,
    recheck_days: Optional[int] = None,
) -> Schedule:
    """Effective schedule of a :func:`wake_plan`: its date first, then the legacy reason
    date, then ``recheck_days`` after it was parked (ask)."""
    plan = wake_plan(conn, task_id, scheduled_until, scheduled_then)
    reason = plan.reason
    if plan.until:
        return Schedule(task_id, int(plan.until), plan.then or DEFAULT_SCHEDULE_THEN, "column", reason)
    legacy = until_from_reason(reason)
    if legacy is not None:
        return Schedule(task_id, legacy, DEFAULT_SCHEDULE_THEN, "reason", reason)
    days = recheck_days if recheck_days is not None else configured_recheck_days()
    if days <= 0:
        return Schedule(task_id, None, DEFAULT_SCHEDULE_THEN, "undated", reason)
    return Schedule(task_id, int(plan.since) + days * 86400, DEFAULT_SCHEDULE_THEN, "undated", reason)


def schedule_label(conn: sqlite3.Connection, task) -> str:
    """Display string for a scheduled card, e.g. ``⏱ → 2026-10-03 start``."""
    s = schedule_for(
        conn, task.id, scheduled_until=getattr(task, "scheduled_until", None),
        scheduled_then=getattr(task, "scheduled_then", None),
    )
    if s.wake_at is None:
        return "⏱ undated (no recheck)"
    if s.source == "undated":
        return f"⏱ → {format_until(s.wake_at)} {s.then} (undated recheck)"
    unit = wake_plan(conn, task.id, None, None).unit
    return f"⏱ → {unit_prefix(unit)}{format_until(s.wake_at)} {s.then}"


def unit_prefix(unit: Optional[str]) -> str:
    return f"unit {unit} or " if unit else ""


def due_scheduled(
    conn: sqlite3.Connection, now: Optional[float] = None, *, recheck_days: Optional[int] = None,
) -> list[Schedule]:
    """Scheduled cards whose wake time has passed (parents not yet considered)."""
    now = time.time() if now is None else now
    days = recheck_days if recheck_days is not None else configured_recheck_days()
    due = []
    for row in conn.execute(
        "SELECT id, scheduled_until, scheduled_then FROM tasks WHERE status = 'scheduled' ORDER BY created_at"
    ).fetchall():
        s = schedule_for(
            conn, row["id"], scheduled_until=row["scheduled_until"],
            scheduled_then=row["scheduled_then"], recheck_days=days,
        )
        if s.wake_at is not None and s.wake_at <= now:
            due.append(s)
    return due


def _wake_one(conn: sqlite3.Connection, s: Schedule, *, woke_by: Optional[str] = None) -> Optional[str]:
    """Apply one wake inside the caller's write txn; returns the new status or
    None when the card moved on (no longer scheduled) or must keep waiting."""
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_host_seal import clear_hold, record_hold

    parents_done = kb._parents_satisfied(conn, s.task_id)
    clear = "scheduled_until = NULL, scheduled_then = NULL"
    if s.then == "ask":
        if not parents_done:
            return None
        if conn.execute(
            f"UPDATE tasks SET status = 'blocked', {clear} WHERE id = ? AND status = 'scheduled'",
            (s.task_id,),
        ).rowcount != 1:
            return None
        reason = f"woke from scheduled ({s.label}): {s.reason}".rstrip(": ")
        kb._append_event(conn, s.task_id, "blocked", {
            "reason": reason[:_REASON_CAP], "woke_from": "scheduled",
        })
        record_hold(conn, s.task_id, "blocked", {"reason": reason[:_REASON_CAP]})
        return "blocked"
    landing = "ready" if parents_done else "todo"
    kb._reclaim_dangling_run(
        conn, s.task_id, statuses=("scheduled",), now=int(time.time()),
        note="invariant recovery on scheduled wake",
    )
    if conn.execute(
        f"UPDATE tasks SET status = ?, current_run_id = NULL, consecutive_failures = 0, "
        f"last_failure_error = NULL, {clear} WHERE id = ? AND status = 'scheduled'",
        (landing, s.task_id),
    ).rowcount != 1:
        return None
    # ``unblocked`` (not a new kind) so every reader that pairs blocked/unblocked
    # events (sticky-block detection, resume status) treats the wake as a release.
    payload = {"status": landing, "woke_from": "scheduled", "then": "start", "schedule": s.label}
    if woke_by:
        payload["woke_by"] = woke_by
    kb._append_event(conn, s.task_id, "unblocked", payload)
    # Only a park ends here. A ``blocked`` hold means SQL turned a blocked card into a due one.
    clear_hold(conn, s.task_id, kind="scheduled")
    return landing


def wake_due_scheduled(
    conn: sqlite3.Connection, *, now: Optional[float] = None,
    recheck_days: Optional[int] = None, dry_run: bool = False,
) -> list[tuple[str, str]]:
    """Wake every due scheduled card. Returns ``[(task_id, new_status)]``.

    ``dry_run`` writes nothing and reports the status each card WOULD take
    (ask-mode cards with an open parent are left out either way). Opens its own
    IMMEDIATE txn — call OUTSIDE any write txn.
    """
    from hermes_cli import kanban_db as kb

    due = due_scheduled(conn, now, recheck_days=recheck_days)
    if not due:
        return []
    if dry_run:
        out = []
        for s in due:
            parents_done = kb._parents_satisfied(conn, s.task_id)
            if s.then == "ask":
                if parents_done:
                    out.append((s.task_id, "blocked"))
            else:
                out.append((s.task_id, "ready" if parents_done else "todo"))
        return out
    woke: list[tuple[str, str]] = []
    with kb.write_txn(conn):
        for s in due:
            status = _wake_one(conn, s)
            if status:
                woke.append((s.task_id, status))
    return woke


def waits_for_week_reset(reason: str, wake_at: float, resets_at: float) -> bool:
    """True when a park dated ``wake_at`` waits for the Anthropic week reset at ``resets_at``:
    the reason mentions quota, the date is near the reset, and the reason names neither the
    5-hour session (without the week) nor only another provider. The session check matters in
    the last hours of the week, where the date alone cannot tell the two windows apart."""
    if not QUOTA_PARK_RE.search(reason):
        return False
    if not resets_at - QUOTA_PARK_EARLY_S <= wake_at <= resets_at + QUOTA_PARK_SLACK_S:
        return False
    if _SESSION_PARK_RE.search(reason) and not _WEEK_RE.search(reason):
        return False
    return not _OTHER_PROVIDER_RE.search(reason) or bool(_ANTHROPIC_RE.search(reason))


def unit_states(names: list[str]) -> dict[str, str]:
    """``{unit: ActiveState}`` of systemd user units, from one ``systemctl`` call. Empty when the
    state cannot be read (no systemctl, no user bus, timeout). A unit that ended and was collected
    reads ``inactive``."""
    from tools.process_registry import systemd_user_bus_env

    binary = shutil.which("systemctl")
    if binary is None:
        return {}
    try:
        result = subprocess.run(
            [binary, "--user", "show", "-p", "Id,ActiveState", "--", *names],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=_UNIT_PROBE_TIMEOUT_S, stdin=subprocess.DEVNULL, env=systemd_user_bus_env(), check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return {}
    if result.returncode != 0:
        return {}
    states: dict[str, str] = {}
    for block in result.stdout.split("\n\n"):
        props = dict(line.split("=", 1) for line in block.splitlines() if "=" in line)
        if props.get("Id") and props.get("ActiveState"):
            states[props["Id"]] = props["ActiveState"]
    return states


def require_running_unit(unit: str) -> None:
    """Refuse (``ValueError``) to park on a unit that already ended, does not exist or cannot be read."""
    state = unit_states([unit]).get(unit)
    if state is None:
        raise ValueError(f"cannot read unit state here ({unit}): park with until only")
    if state in _UNIT_ENDED_STATES:
        raise ValueError(f"unit {unit} is not running: read its result now instead of parking")


def _parking_worker_alive(conn: sqlite3.Connection, task_id: str) -> bool:
    from hermes_cli.kanban_db_dispatch import _worker_alive

    run = conn.execute(
        "SELECT worker_pid, worker_started_at FROM task_runs WHERE task_id = ? ORDER BY id DESC LIMIT 1",
        (task_id,),
    ).fetchone()
    return run is not None and _worker_alive(run["worker_pid"], run["worker_started_at"])


def wake_ended_units(conn: sqlite3.Connection, *, dry_run: bool = False) -> list[tuple[str, str]]:
    """Start every scheduled card whose awaited unit has ended. Returns ``[(task_id, new_status)]``;
    ``dry_run`` writes nothing. A card whose parking worker is still exiting waits for the next tick.
    Opens its own IMMEDIATE txn — call OUTSIDE any write txn."""
    from hermes_cli import kanban_db as kb

    query = "SELECT id, scheduled_until, scheduled_then FROM tasks WHERE status = 'scheduled'"
    plans = [(row["id"], wake_plan(conn, *row)) for row in conn.execute(f"{query} ORDER BY created_at").fetchall()]
    waits = [(task_id, plan) for task_id, plan in plans if plan.unit]
    if not waits:
        return []
    states = unit_states(sorted({str(plan.unit) for _, plan in waits}))
    ended = [(task_id, plan) for task_id, plan in waits
             if states.get(str(plan.unit)) in _UNIT_ENDED_STATES and not _parking_worker_alive(conn, task_id)]
    if dry_run:
        return [(task_id, "ready" if kb._parents_satisfied(conn, task_id) else "todo") for task_id, _ in ended]
    woke: list[tuple[str, str]] = []
    if not ended:
        return woke
    with kb.write_txn(conn):
        for task_id, plan in ended:
            row = conn.execute(f"{query} AND id = ?", (task_id,)).fetchone()
            if row is None or wake_plan(conn, *row) != plan:  # released or re-parked since the probe
                continue
            status = _wake_one(conn, Schedule(task_id, plan.until, "start", "column", plan.reason),
                               woke_by=f"unit {plan.unit} ended")
            if status:
                woke.append((task_id, status))
    return woke


def quota_parks(
    conn: sqlite3.Connection, resets_at: Optional[float], now: Optional[float] = None,
) -> list[Schedule]:
    """Scheduled cards with a future wake date that wait for the Anthropic week reset
    (:func:`waits_for_week_reset`); session and other-provider parks wait for their date.
    Undated parks never match (nothing says they wait for this reset)."""
    now = time.time() if now is None else now
    if resets_at is None:
        return []
    out = []
    for row in conn.execute(
        "SELECT id, scheduled_until, scheduled_then FROM tasks WHERE status = 'scheduled' ORDER BY created_at"
    ).fetchall():
        s = schedule_for(conn, row["id"], scheduled_until=row["scheduled_until"],
                         scheduled_then=row["scheduled_then"], recheck_days=0)
        if (s.wake_at is not None and s.source != "undated" and now < s.wake_at
                and waits_for_week_reset(s.reason, s.wake_at, resets_at)):
            out.append(s)
    return out


def wake_quota_parks(
    conn: sqlite3.Connection, *, resets_at: Optional[float], now: Optional[float] = None, dry_run: bool = False,
) -> list[tuple[str, str]]:
    """Start every quota park now (quota mode ``open``). Returns ``[(task_id, new_status)]``;
    ``dry_run`` writes nothing. Opens its own IMMEDIATE txn — call OUTSIDE any write txn."""
    from hermes_cli import kanban_db as kb

    parks = quota_parks(conn, resets_at, now)
    if dry_run:
        return [(s.task_id, "ready" if kb._parents_satisfied(conn, s.task_id) else "todo") for s in parks]
    woke: list[tuple[str, str]] = []
    if not parks:
        return woke
    with kb.write_txn(conn):
        for s in parks:
            status = _wake_one(conn, Schedule(s.task_id, s.wake_at, "start", s.source, s.reason),
                               woke_by="quota mode open")
            if status:
                woke.append((s.task_id, status))
    return woke


def tick_wake_scheduled(conn: sqlite3.Connection, *, dry_run: bool) -> list[tuple[str, str]]:
    """Dispatcher-tick wake passes: dates, then ended units. A failure is logged, never costs the
    tick or the other pass."""
    woke: list[tuple[str, str]] = []
    try:
        woke = wake_due_scheduled(conn, dry_run=dry_run)
    except (sqlite3.Error, ValueError):  # board busy/locked or a malformed schedule: next tick retries
        logging.getLogger(__name__).exception("kanban dispatcher: scheduled wake pass failed")
    return woke + _tick_wake_ended_units(conn, dry_run=dry_run, seen={task_id for task_id, _ in woke})


def _tick_wake_ended_units(
    conn: sqlite3.Connection, *, dry_run: bool, seen: set[str],
) -> list[tuple[str, str]]:
    """Unit pass of the tick, minus cards the dated pass already reported (a dry run wakes nothing,
    so a card can match both)."""
    try:
        return [w for w in wake_ended_units(conn, dry_run=dry_run) if w[0] not in seen]
    except (sqlite3.Error, OSError, ValueError):  # dated wakes are committed and must reach the caller
        logging.getLogger(__name__).exception("kanban dispatcher: unit wake pass failed")
        return []


def tick_wake_quota_parks(conn: sqlite3.Connection, routing: Any, *, dry_run: bool) -> list[tuple[str, str]]:
    """In Anthropic quota mode ``open`` (``routing.spend_down()``), start cards parked for quota
    (:func:`wake_quota_parks`). *routing* is the tick's ``RoutingContext`` or None. A failure is
    logged, never costs the tick."""
    if routing is None or not routing.spend_down():
        return []
    try:
        return wake_quota_parks(conn, resets_at=routing.quota_mode().resets_at, now=routing.now, dry_run=dry_run)
    except (sqlite3.Error, OSError, ValueError):  # board busy, quota state unreadable: next tick retries
        logging.getLogger(__name__).exception("kanban dispatcher: quota park wake failed")
        return []
