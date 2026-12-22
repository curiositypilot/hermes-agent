"""Provider outages derived from the board's own runs (intake t_96ce99d9).

A worker whose provider refuses the sign-in or the model exits
``KANBAN_TERMINAL_PROVIDER_EXIT_CODE`` and its run is closed with
``metadata.terminal_provider``. One such card is that card's problem; several distinct
cards in a row on one provider are the provider's. While that lasts the router holds the
provider's cards (``RoutingContext.outage_refusal``), lets one test card through per
interval, and the crash accounting charges no card for it (``_account_crashes``).

State is replayed from ``task_runs`` + each run's newest ``routed`` event on every call: no
table, nothing to reset by hand. ``kanban_db`` is late-imported (cycle).
"""

from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Optional

logger = logging.getLogger(__name__)

OUTAGE_MIN_CARDS = 3
OUTAGE_LOOKBACK_SECONDS = 24 * 3600
PROBE_BASE_SECONDS = 900
PROBE_MAX_SECONDS = 3600
_SAMPLE_MAX_CHARS = 200

# The worker itself ended the run, so the provider answered it. ``review_requested`` and the
# other handoffs count like ``completed``: most implementation cards never end ``completed``,
# and a successful test card must be able to close the outage.
_PROVIDER_WORKED_OUTCOMES = frozenset({"completed", "blocked", "review_requested", "changes_requested", "scheduled"})

_ROUTED = ("(SELECT e.payload FROM task_events e WHERE e.run_id = r.id AND e.kind = 'routed' "
           "ORDER BY e.id DESC LIMIT 1) AS routed")


@dataclass(frozen=True)
class Outage:
    since: int
    """End of the first failure in the streak."""
    last_failure: int
    failures: int
    next_probe: int
    sample_error: str = ""
    cards: Mapping[str, int] = field(default_factory=dict)
    """task id -> its latest failed run in the streak."""
    probe_started: Optional[int] = None
    """Start of the test card in flight, if any."""

    def describe(self) -> str:
        text = f"provider refused sign-in or model ({len(self.cards)} cards)"
        return f"{text}: {self.sample_error}" if self.sample_error else text


@dataclass
class _Streak:
    """Consecutive refusals on one provider while replaying its runs in end order."""

    since: int = 0
    last_failure: int = 0
    failures: int = 0
    wait: int = PROBE_BASE_SECONDS
    sample: str = ""
    cards: dict[str, int] = field(default_factory=dict)

    @property
    def open(self) -> bool:
        return len(self.cards) >= OUTAGE_MIN_CARDS

    def fail(self, row: sqlite3.Row, meta: dict) -> None:
        ended = int(row["ended_at"])
        # Only a run started once the wait was over is a failed test; the others were
        # already in flight when the outage opened and must not stretch the wait.
        if self.open and int(row["started_at"] or 0) >= self.last_failure + self.wait:
            self.wait = min(self.wait * 2, PROBE_MAX_SECONDS)
        self.since = self.since or ended
        self.last_failure = ended
        self.failures += 1
        self.cards[row["task_id"]] = int(row["id"])
        self.sample = _sample_error(meta) or self.sample


def _json_obj(text: Any) -> dict:
    try:
        value = json.loads(text or "{}")
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def provider_key(provider: Any) -> str:
    return str(provider or "").strip().lower()


def _sample_error(meta: dict) -> str:
    """The provider's own words from the worker's last output, on one line."""
    text = " ".join(str(meta.get("worker_output") or "").split())
    return text.rpartition("Provider said: ")[2][:_SAMPLE_MAX_CHARS]


def provider_outages(conn: sqlite3.Connection, now: float) -> dict[str, Outage]:
    """``provider -> Outage`` for every provider refusing the whole board at ``now``.

    Opens at ``OUTAGE_MIN_CARDS`` distinct cards refused with no run in between that the
    worker ended itself; such a run closes it."""
    try:
        rows = conn.execute(
            f"SELECT r.id, r.task_id, r.started_at, r.ended_at, r.outcome, r.metadata, {_ROUTED} "
            "FROM task_runs r WHERE r.ended_at > ? AND r.ended_at <= ? ORDER BY r.ended_at, r.id",
            (int(now) - OUTAGE_LOOKBACK_SECONDS, int(now)),
        ).fetchall()
    except sqlite3.Error:
        logger.debug("provider outage query failed; no outage this tick", exc_info=True)
        return {}
    streaks: dict[str, _Streak] = {}
    for row in rows:
        worked = row["outcome"] in _PROVIDER_WORKED_OUTCOMES
        meta = {} if worked else _json_obj(row["metadata"])
        if not worked and not meta.get("terminal_provider"):
            continue
        provider = provider_key(_json_obj(row["routed"]).get("provider"))
        if not provider:
            continue
        if worked:
            streaks.pop(provider, None)
        else:
            streaks.setdefault(provider, _Streak()).fail(row, meta)
    outages = {
        p: Outage(s.since, s.last_failure, s.failures, s.last_failure + s.wait, s.sample, s.cards)
        for p, s in streaks.items() if s.open
    }
    return _with_probes(conn, outages) if outages else outages


def _with_probes(conn: sqlite3.Connection, outages: dict[str, Outage]) -> dict[str, Outage]:
    rows = conn.execute(
        f"SELECT r.started_at, {_ROUTED} FROM tasks t JOIN task_runs r ON r.id = t.current_run_id "
        "WHERE t.status = 'running'").fetchall()
    for row in rows:
        provider = provider_key(_json_obj(row["routed"]).get("provider"))
        outage, started = outages.get(provider), int(row["started_at"] or 0)
        if outage is not None and started > outage.last_failure:
            outages[provider] = replace(outage, probe_started=max(started, outage.probe_started or 0))
    return outages


def failed_in_outage(conn: sqlite3.Connection, task_id: str, outages: Mapping[str, Outage]) -> bool:
    """True when the card's latest run is one of the refusals of an open outage."""
    if not outages:
        return False
    latest = conn.execute("SELECT MAX(id) FROM task_runs WHERE task_id = ?", (task_id,)).fetchone()[0]
    return latest is not None and any(o.cards.get(task_id) == latest for o in outages.values())


def release_outage_blocks(conn: sqlite3.Connection, outages: Mapping[str, Outage]) -> list[str]:
    """Unblock the cards the breaker parked before the outage was recognisable.

    Only a card whose newest lifecycle event is still that ``terminal_provider`` trip: one
    blocked since by a person or for another reason stays blocked."""
    from hermes_cli import kanban_db as _kb
    from hermes_cli.kanban_db_dispatch_holds import _last_streak_event

    released: list[str] = []
    for task_id in dict.fromkeys(tid for o in outages.values() for tid in o.cards):
        kind, payload = _last_streak_event(conn, task_id)
        if (kind == "gave_up" and payload.get("terminal_provider")
                and failed_in_outage(conn, task_id, outages) and _kb.unblock_task(conn, task_id)):
            released.append(task_id)
    if released:
        logger.warning("kanban dispatcher: provider outage (%s); released %d card(s) it had blocked: %s",
                       ", ".join(sorted(outages)), len(released), ", ".join(released))
    return released
