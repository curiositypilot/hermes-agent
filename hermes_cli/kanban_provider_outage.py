"""Provider outages derived from the board's own runs (intake t_96ce99d9).

A provider that refuses the sign-in or the model leaves one of two marks. The worker switches
to a fallback on another provider and goes on (``provider_fallback`` event: *switched*), or it
has none left, exits ``KANBAN_TERMINAL_PROVIDER_EXIT_CODE`` and its run is closed with
``metadata.terminal_provider`` (*stranded*). One such card is that card's problem; several
distinct cards in a row on one provider are the provider's.

While that lasts the router (``RoutingContext.outage_refusal``) holds the stranded cards, or
every card of the provider once the fallback rescues nobody either (``Outage.holds_all``). It
lets one test card through per interval, and the crash accounting charges no card for the
outage (``_account_crashes``).

State is replayed from ``task_runs`` + the runs' routing events on every call: no table,
nothing to reset by hand. ``kanban_db`` is late-imported (cycle).
"""

from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import dataclass, field, replace
from typing import Any, Iterator, Mapping, NamedTuple, Optional

from agent.provider_policy import FALLBACK_DISABLED_REASON
from hermes_cli.turn_exit import TERMINAL_PROVIDER_REASONS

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

# CROSS JOIN pins the order: from the few recent runs into ``idx_events_run``, not a scan of
# every event on the board (this runs each tick).
_ROUTING_EVENTS_SQL = (
    "SELECT e.run_id, e.kind, e.payload, e.created_at FROM task_runs r "
    "CROSS JOIN task_events e ON e.run_id = r.id WHERE (r.ended_at > ? OR r.ended_at IS NULL) "
    "AND e.kind IN ('routed', 'provider_fallback', 'provider_denied') ORDER BY e.id")


@dataclass(frozen=True)
class Outage:
    since: int
    """Time of the first refusal in the streak."""
    last_failure: int
    failures: int
    next_probe: int
    sample_error: str = ""
    cards: Mapping[str, int] = field(default_factory=dict)
    """Stranded cards: task id -> its latest refused run in the streak."""
    refused: int = 0
    """Distinct refused cards, switched ones included."""
    holds_all: bool = False
    """The fallback serves nobody either: hold every card, not only ``cards``."""
    probe_started: Optional[int] = None
    """Start of the test card in flight, if any."""

    def holds(self, task_id: Optional[str]) -> bool:
        """Whether the outage applies to this card; its run is then a test of the provider."""
        return self.holds_all or task_id in self.cards

    def describe(self) -> str:
        text = f"provider refused sign-in or model ({self.refused} cards)"
        return f"{text}: {self.sample_error}" if self.sample_error else text


class _Step(NamedTuple):
    """One recorded fact about a run's routed provider."""

    at: int
    kind: str
    """``switched`` / ``stranded`` (refusals), ``clean`` (never left the provider and ended by
    the worker) or ``rescued`` (left it for any reason and ended by the worker)."""
    provider: str
    run: sqlite3.Row
    sample: str = ""
    no_fallback_by_class: bool = False


@dataclass
class _Streak:
    """Refusals by one provider since its last clean run, while replaying in time order."""

    since: int = 0
    last_failure: int = 0
    failures: int = 0
    wait: int = PROBE_BASE_SECONDS
    sample: str = ""
    refused: set[str] = field(default_factory=set)
    stranded: dict[str, int] = field(default_factory=dict)
    unrescued: set[str] = field(default_factory=set)
    """Cards stranded since the last rescued run. One whose data class forbids a fallback is
    left out: it says nothing about whether the fallback works for the others."""

    @property
    def open(self) -> bool:
        return len(self.refused) >= OUTAGE_MIN_CARDS

    @property
    def holds_all(self) -> bool:
        return len(self.unrescued) >= OUTAGE_MIN_CARDS

    def refuse(self, step: _Step) -> None:
        task_id = step.run["task_id"]
        # Only a held card's run started once the wait was over is a failed test; the others
        # were in flight when the outage opened, or never held, and must not stretch the wait.
        if (self.open and (self.holds_all or task_id in self.stranded)
                and int(step.run["started_at"] or 0) >= self.last_failure + self.wait):
            self.wait = min(self.wait * 2, PROBE_MAX_SECONDS)
        self.since = self.since or step.at
        self.last_failure = step.at
        self.failures += 1
        self.sample = step.sample or self.sample
        self.refused.add(task_id)
        if step.kind == "switched":
            self.stranded.pop(task_id, None)
            return
        self.stranded[task_id] = int(step.run["id"])
        if not step.no_fallback_by_class:
            self.unrescued.add(task_id)

    def outage(self) -> Outage:
        return Outage(self.since, self.last_failure, self.failures, self.last_failure + self.wait,
                      self.sample, self.stranded, len(self.refused), self.holds_all)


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


@dataclass
class _RunRouting:
    """What the events of one run say about its provider."""

    provider: str = ""
    """Newest routed provider."""
    hops: list[tuple[int, dict]] = field(default_factory=list)
    no_fallback_by_class: bool = False

    def add(self, event: sqlite3.Row) -> None:
        payload = _json_obj(event["payload"])
        if event["kind"] == "routed":
            self.provider = provider_key(payload.get("provider"))
        elif event["kind"] == "provider_fallback":
            self.hops.append((int(event["created_at"]), payload))
        elif payload.get("phase") == "fallback" and payload.get("reason") == FALLBACK_DISABLED_REASON:
            self.no_fallback_by_class = True

    def left(self) -> list[tuple[int, Any]]:
        """``(time, reason)`` of each switch from the routed provider to another one."""
        return [(at, hop.get("reason")) for at, hop in self.hops
                if provider_key(hop.get("from_provider")) == self.provider != provider_key(hop.get("to_provider"))]


def _run_steps(run: sqlite3.Row, routing: _RunRouting) -> Iterator[_Step]:
    left = routing.left()
    for at, reason in left:
        if reason in TERMINAL_PROVIDER_REASONS:
            yield _Step(at, "switched", routing.provider, run)
    if run["ended_at"] is None:
        return
    ended = int(run["ended_at"])
    if run["outcome"] in _PROVIDER_WORKED_OUTCOMES:
        yield _Step(ended, "rescued" if left else "clean", routing.provider, run)
        return
    meta = _json_obj(run["metadata"])
    if meta.get("terminal_provider"):
        yield _Step(ended, "stranded", routing.provider, run, _sample_error(meta), routing.no_fallback_by_class)


def _recorded_steps(conn: sqlite3.Connection, since: int, until: int) -> list[_Step]:
    """Every step in ``(since, until]`` in time order; a switch counts while its run is open."""
    runs = conn.execute(
        "SELECT id, task_id, started_at, ended_at, outcome, metadata FROM task_runs "
        "WHERE ended_at > ? OR ended_at IS NULL", (since,)).fetchall()
    routings: dict[int, _RunRouting] = {}
    for event in conn.execute(_ROUTING_EVENTS_SQL, (since,)):
        routings.setdefault(event["run_id"], _RunRouting()).add(event)
    steps = [step for run in runs if (routing := routings.get(run["id"])) and routing.provider
             for step in _run_steps(run, routing) if since < step.at <= until]
    return sorted(steps, key=lambda s: (s.at, s.kind != "switched", s.run["id"]))


def provider_outages(conn: sqlite3.Connection, now: float) -> dict[str, Outage]:
    """``provider -> Outage`` for every provider refusing the whole board at ``now``.

    Opens at ``OUTAGE_MIN_CARDS`` distinct refused cards with no clean run in between; a clean
    run closes it. A run a fallback rescued proves only that the fallback works, so it ends
    ``holds_all`` and not the outage."""
    try:
        steps = _recorded_steps(conn, int(now) - OUTAGE_LOOKBACK_SECONDS, int(now))
    except sqlite3.Error:
        logger.debug("provider outage query failed; no outage this tick", exc_info=True)
        return {}
    streaks: dict[str, _Streak] = {}
    for step in steps:
        if step.kind == "clean":
            streaks.pop(step.provider, None)
        elif step.kind != "rescued":
            streaks.setdefault(step.provider, _Streak()).refuse(step)
        elif step.provider in streaks:
            streaks[step.provider].unrescued.clear()
    outages = {p: s.outage() for p, s in streaks.items() if s.open}
    return _with_probes(conn, outages) if outages else outages


def _with_probes(conn: sqlite3.Connection, outages: dict[str, Outage]) -> dict[str, Outage]:
    rows = conn.execute(
        f"SELECT r.task_id, r.started_at, {_ROUTED} FROM tasks t JOIN task_runs r ON r.id = t.current_run_id "
        "WHERE t.status = 'running'").fetchall()
    for row in rows:
        provider = provider_key(_json_obj(row["routed"]).get("provider"))
        outage, started = outages.get(provider), int(row["started_at"] or 0)
        if outage is not None and outage.holds(row["task_id"]) and started > outage.last_failure:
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
    blocked since by a person or for another reason stays blocked. A card with a host hold stays
    too: a trip records none, and the rows read here can be forged with SQL from the sandbox."""
    from hermes_cli import kanban_db as _kb
    from hermes_cli import kanban_host_seal
    from hermes_cli.kanban_db_dispatch_holds import _last_streak_event

    released: list[str] = []
    for task_id in dict.fromkeys(tid for o in outages.values() for tid in o.cards):
        kind, payload = _last_streak_event(conn, task_id)
        if (kind == "gave_up" and payload.get("terminal_provider")
                and failed_in_outage(conn, task_id, outages)
                and kanban_host_seal.read_hold(conn, task_id) is None and _kb.unblock_task(conn, task_id)):
            released.append(task_id)
    if released:
        logger.warning("kanban dispatcher: provider outage (%s); released %d card(s) it had blocked: %s",
                       ", ".join(sorted(outages)), len(released), ", ".join(released))
    return released
