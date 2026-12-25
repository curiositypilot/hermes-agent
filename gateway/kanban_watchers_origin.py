"""Origin push: batch status wakes for cards a chat created (``delivery_mode`` origin/origin_fail).

``hermes kanban create`` run from a gateway chat turn subscribes that chat in ``origin`` mode
(``hermes_cli/kanban_origin.py``); a child of such a card inherits ``origin_fail``. Neither mode
ever sends the passive per-card ping. The notifier asks :class:`OriginPlanner` whether a claimed
batch of events earns a wake of the origin session:

(a) a batch card completes and every card of its batch (same chat + ``origin_batch``) is done
    or archived -> one all-done wake;
(b) a batch card completes or fails without a fail line of its own (c), no open card of the
    batch can move any more, and a finished card was never reported -> one ``origin_settled``
    wake with those results. A completion in a batch that can still move starts no turn;
(c) ``gave_up`` / ``block_loop_detected`` / ``blocked`` / ``origin_stalled`` on a batch card or
    an ``origin_fail`` child -> wake now, once per card per kind per 24 h. ``crashed`` and
    ``timed_out`` stay silent (the dispatcher retries them). ``origin_stalled`` events
    (``hermes_cli/kanban_db_origin_stall.py``) of one batch claimed in the same tick share one wake.
    The wake also lists the batch's finished cards that were never reported. A budget pause holds
    every card of a batch, so each batch hears about it once: a card that stalls on a later tick
    of the same pause (same cause and lift time) adds no line; a moved lift time is a new pause.

After every accepted wake each card it covered gets an ``origin_woken`` event
``{"reason": <fail kind>|"all_done"|"finished", "event_ids": [...], "batch": <origin_batch>,
"wake": <digest of the wake text>}``, so other readers (the orchestrator brief) can skip what the chat
already heard. A finished card is unreported while no such row holds the id of its latest ``completed``
event. A wake the model refused twice was never heard: ``gateway/kanban_wake_hold.py`` turns its rows
into ``origin_unheard``.

Decisions use the triggering event's timestamp, so a gateway catching up after downtime decides
exactly as it would have live. Wake times are written to the subscriptions' delivery metadata
(no schema change) only after the wake was accepted, so a rewound delivery re-decides cleanly.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

from agent.i18n import t

ORIGIN_MODES = frozenset({"origin", "origin_fail"})
FAIL_KINDS = ("gave_up", "block_loop_detected", "blocked", "origin_stalled")
_BATCH_KINDS = frozenset({"completed", *FAIL_KINDS})
FAIL_REPEAT_SECONDS = 24 * 3600
_DONE_STATUSES = frozenset({"done", "archived"})
# A card here (or a ``todo`` card behind one) stays put until somebody acts on it or its date comes.
_STUCK_STATUSES = frozenset({"blocked", "triage", "scheduled"})
# Delivery-metadata keys (scalar values only: ``_encode_notify_delivery_metadata``).
DONE_WAKE_KEY = "origin_done_wake"
FAIL_WAKE_PREFIX = "origin_fail_wake_"
# Budget pauses the batch already heard about: comma-separated ``_hold_episode`` keys, oldest first.
HOLD_EPISODES_KEY = "origin_hold_episodes"
# The batch those keys belong to: a card created under a parent card copies the parent's metadata,
# and a card of another batch still needs its own announcement.
HOLD_BATCH_KEY = "origin_hold_batch"
_MAX_EPISODES = 8
_MAX_LISTED = 12


@dataclass(frozen=True)
class OriginSettings:
    enabled: bool = True


def origin_settings(user_config: Any) -> OriginSettings:
    """``kanban.origin_push`` from *user_config*; missing or invalid values keep the defaults."""
    section = (((user_config or {}).get("kanban") or {}).get("origin_push") or {}) \
        if isinstance(user_config, dict) else {}
    if not isinstance(section, dict):
        section = {}
    return OriginSettings(enabled=bool(section.get("enabled", True)))


@dataclass
class OriginWake:
    """One planned wake of the origin session plus the bookkeeping to write once it lands."""
    parts: list
    kinds: set
    # (sub key dict, metadata patch) pairs for ``merge_notify_delivery_metadata``.
    records: list = field(default_factory=list)
    # task_id -> (sub key dict, ``origin_woken`` payload) for ``record_origin_woken``.
    covered: dict = field(default_factory=dict)
    # Claims of the stall subs this wake absorbed: they ride on it and rewind with it.
    riders: list = field(default_factory=list)
    # ``_hold_episode`` keys of its own card's stall lines, and those ``records`` already stamps.
    episodes: list = field(default_factory=list)
    stamped: list = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n\n".join([t("gateway.kanban.origin.header"), *self.parts, t("gateway.kanban.origin.guidance")])

    def cover(self, task_id: str, ref: dict, reason: str, event_ids: list, batch: Any) -> None:
        """Mark *task_id* as covered; a card covered twice keeps its first reason."""
        if task_id in self.covered:
            seen = self.covered[task_id][1]["event_ids"]
            seen.extend(i for i in event_ids if i not in seen)
            return
        self.covered[task_id] = (ref, {"reason": reason, "event_ids": list(event_ids), "batch": batch})

    def absorb(self, other: OriginWake) -> None:
        """Fold *other* (a stall wake of the same batch) into this wake."""
        self.parts.extend(other.parts)
        self.kinds |= other.kinds
        self.records.extend(other.records)
        for task_id, (ref, payload) in other.covered.items():
            self.cover(task_id, ref, payload["reason"], payload["event_ids"], payload["batch"])


def _first_line(text: Any, limit: int) -> str:
    line = (str(text or "").strip().splitlines() or [""])[0].strip()
    return line if len(line) <= limit else line[: limit - 1] + "…"


def _sub_ref(row: dict) -> dict:
    return {"task_id": row["task_id"], "platform": row["platform"], "chat_id": row["chat_id"],
            "thread_id": row.get("thread_id") or ""}


def _batch_group(sub: dict, batch: Any) -> tuple:
    return (sub["platform"], sub["chat_id"], sub.get("thread_id") or "", batch)


def _stall_reason(payload: dict) -> str:
    """\"waiting to start for N min (<hold>)\" or \"running N min, no update for Q min; last note: …\"."""
    if payload.get("stall") == "running":
        note = _first_line(payload.get("last_note") or "", 160)
        return t("gateway.kanban.origin.stall_running", minutes=_int(payload.get("minutes")),
                 quiet=_int(payload.get("quiet_minutes")),
                 note=t("gateway.kanban.origin.stall_note", note=note) if note else "")
    hold = _first_line(payload.get("hold") or "", 160)
    waiting = t("gateway.kanban.origin.stall_ready", minutes=_int(payload.get("minutes")),
                hold=t("gateway.kanban.origin.stall_hold", hold=hold) if hold else "")
    retry_at = payload.get("retry_at")
    return waiting + t("gateway.kanban.origin.stall_lifts", time=_clock(retry_at)) if retry_at else waiting


def _gave_up_reason(payload: dict) -> str:
    """How often the card failed. Never ``payload["error"]``: that is the worker's last output, and a
    quoted provider refusal can get the wake itself refused."""
    failures = _int(payload.get("failures"))
    return t("gateway.kanban.ping.failed_n_times", count=failures) if failures else ""


def _clock(at: int) -> str:
    """*at* as local ``HH:MM``, with the date when that is not today."""
    from hermes_time import now
    current = now()
    local = datetime.fromtimestamp(at, tz=current.tzinfo)
    return local.strftime("%H:%M" if local.date() == current.date() else "%Y-%m-%d %H:%M")


def _hold_episode(payload: dict) -> str:
    """Key of the budget pause behind a stall: its cause and lift time, without the card's own
    priority. "" when it is none: a run, a respawn guard, no hold, or a wait for a free slot."""
    from hermes_cli.kanban_db_dispatch_holds import _ROUTING_HOLD_REASONS
    from hermes_cli.kanban_routing import is_queue_hold
    hold = str(payload.get("hold") or "")
    reason, _, note = hold.partition(": ")
    if (payload.get("stall") != "ready" or reason not in _ROUTING_HOLD_REASONS.values()
            or is_queue_hold({"reason": reason, "note": note})):
        return ""
    cause = re.sub(r" \(card P\d+\)$", "", hold)
    return hashlib.sha256(f"{cause}|{payload.get('retry_at') or ''}".encode()).hexdigest()[:16]


def _announced_episodes(meta: dict) -> list[str]:
    if meta.get(HOLD_BATCH_KEY) != meta.get("origin_batch"):
        return []
    return [key for key in str(meta.get(HOLD_EPISODES_KEY) or "").split(",") if key]


def _int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


class OriginPlanner:
    """Plans origin wakes for one notifier tick on one board connection.

    A batch earns at most one batch wake per tick even when several of its cards completed in
    the same tick (each card's subscription is claimed separately)."""

    def __init__(self, kb: Any, conn: Any, settings: OriginSettings) -> None:
        self.kb = kb
        self.conn = conn
        self.settings = settings
        self._batches_planned: set = set()
        # (platform, chat, thread, batch) -> the wake this tick's stall lines of that batch join.
        self._stall_wakes: dict = {}
        # The wake the last ``plan`` call folded its sub into (None = not absorbed).
        self.absorbed_into: Optional[OriginWake] = None

    # -- reads --

    def _batch_members(self, sub: dict, batch: str) -> list[dict]:
        from hermes_cli.kanban_db_notify import _decode_notify_delivery_metadata as decode
        rows = self.conn.execute(
            "SELECT task_id, platform, chat_id, thread_id, delivery_metadata FROM kanban_notify_subs "
            "WHERE platform = ? AND chat_id = ? AND thread_id = ? AND delivery_mode = 'origin'",
            (sub["platform"], sub["chat_id"], sub.get("thread_id") or ""),
        ).fetchall()
        members = []
        for row in rows:
            item = dict(row)
            item["delivery_metadata"] = decode(item.get("delivery_metadata"))
            if item["delivery_metadata"].get("origin_batch") != batch:
                continue
            item["task"] = self.kb.get_task(self.conn, item["task_id"])
            if item["task"] is not None:
                members.append(item)
        members.sort(key=lambda m: (m["task"].created_at or 0, m["task_id"]))
        return members

    def _completed_id(self, task: Any) -> Optional[int]:
        row = self.conn.execute(
            "SELECT MAX(id) AS id FROM task_events WHERE task_id = ? AND kind = 'completed'", (task.id,),
        ).fetchone()
        return row["id"] if row is not None else None

    def _handoff(self, task: Any) -> str:
        row = self.conn.execute(
            "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'completed' "
            "ORDER BY id DESC LIMIT 1", (task.id,),
        ).fetchone()
        summary = ""
        if row is not None and row["payload"]:
            import json
            try:
                payload = json.loads(row["payload"])
            except (TypeError, ValueError):
                payload = {}
            summary = (payload or {}).get("summary") or "" if isinstance(payload, dict) else ""
        return _first_line(summary or getattr(task, "result", "") or "", 200)

    def _unreported(self, done: list) -> list[tuple[dict, int]]:
        """``(member, completed event id)`` of the *done* members no accepted wake has covered."""
        found = []
        for m in done:
            completed_id = self._completed_id(m["task"])
            if completed_id is None:
                continue
            rows = self.conn.execute(
                "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'origin_woken'", (m["task_id"],))
            if not any(completed_id in self.kb._json_dict(row["payload"]).get("event_ids", ()) for row in rows):
                found.append((m, completed_id))
        return found

    def _can_move(self, task: Any) -> bool:
        """False when *task*, or an ancestor its ``todo`` chain waits on, needs somebody to act."""
        queue, seen = [task], {task.id}
        while queue:
            current = queue.pop()
            if current.status in _STUCK_STATUSES:
                return False
            if current.status != "todo":
                continue
            for parent_id in self.kb.parent_ids(self.conn, current.id):
                parent = None if parent_id in seen else self.kb.get_task(self.conn, parent_id)
                seen.add(parent_id)
                if parent is not None:
                    queue.append(parent)
        return True

    # -- decisions --

    def plan(self, sub: dict, task: Any, events: list) -> Optional[OriginWake]:
        """The wake this subscription's claimed *events* earn, or None (cursor just advances, or
        the sub rode on an earlier wake: ``absorbed_into``)."""
        self.absorbed_into = None
        if not self.settings.enabled:
            return None
        meta = sub.get("delivery_metadata") or {}
        batch = meta.get("origin_batch")
        wake = OriginWake(parts=[], kinds=set())
        fail_lines = self._plan_failures(wake, sub, task, meta, events)
        batch_text = self._plan_batch(wake, sub, batch, events, failed=bool(fail_lines)) if batch else ""
        if not wake.kinds:
            return None
        wake.parts = [p for p in (batch_text, *fail_lines) if p]
        group = _batch_group(sub, batch)
        if wake.kinds == {"origin_stalled"} and batch and group in self._stall_wakes:
            self.absorbed_into = self._stall_wakes[group]
            self.absorbed_into.absorb(wake)
            self._stamp_episodes(self.absorbed_into, sub, batch, wake.episodes)
            return None  # this card's stall rides on the batch's wake planned earlier this tick
        if "origin_stalled" in wake.kinds and batch:
            self._stall_wakes.setdefault(group, wake)
            self._stamp_episodes(wake, sub, batch, wake.episodes)
        return wake

    def _stamp_episodes(self, wake: OriginWake, sub: dict, batch: str, episodes: list) -> None:
        """Have *wake*, once accepted, mark *episodes* as heard on every card of the batch."""
        new = [key for key in episodes if key not in wake.stamped]
        if not new:
            return
        wake.stamped += new
        for m in self._batch_members(sub, batch):
            seen = [key for key in _announced_episodes(m["delivery_metadata"]) if key not in wake.stamped]
            wake.records.append((_sub_ref(m), {
                HOLD_BATCH_KEY: batch, HOLD_EPISODES_KEY: ",".join([*seen, *wake.stamped][-_MAX_EPISODES:])}))

    def _plan_failures(self, wake: OriginWake, sub: dict, task: Any, meta: dict, events: list) -> list:
        """Fail lines for *events*; adds their kinds, wake stamps and coverage to *wake*."""
        lines: list[str] = []
        kinds: set = set()
        patch: dict = {}
        event_ids: list = []
        title = _first_line(getattr(task, "title", "") or sub["task_id"], 120)
        for ev in events:
            if ev.kind not in FAIL_KINDS or ev.kind in kinds:
                continue
            last = _int(meta.get(FAIL_WAKE_PREFIX + ev.kind))
            # A stamp older than this sub was copied from the parent by inheritance.
            if last < _int(sub.get("created_at")):
                last = 0
            if last and ev.created_at - last < FAIL_REPEAT_SECONDS:
                continue
            payload = ev.payload or {}
            episode = _hold_episode(payload) if ev.kind == "origin_stalled" else ""
            if episode and episode in _announced_episodes(meta):
                continue  # the batch heard about this pause on an earlier tick
            reason = (_stall_reason(payload) if ev.kind == "origin_stalled"
                      else _gave_up_reason(payload) if ev.kind == "gave_up"
                      else _first_line(payload.get("reason") or "", 300))
            lines.append(t(f"gateway.kanban.origin.fail_{ev.kind}", title=title,
                           reason=reason or t("gateway.kanban.origin.no_reason")))
            kinds.add(ev.kind)
            event_ids.append(ev.id)
            patch[FAIL_WAKE_PREFIX + ev.kind] = int(ev.created_at)
            if episode:
                wake.episodes.append(episode)
        if patch:
            wake.kinds |= kinds
            wake.records.append((_sub_ref(sub), patch))
            first = next(k for k in FAIL_KINDS if k in kinds)
            wake.cover(sub["task_id"], _sub_ref(sub), first, event_ids, meta.get("origin_batch"))
        return lines

    def _plan_batch(self, wake: OriginWake, sub: dict, batch: str, events: list, *, failed: bool) -> str:
        """Batch text for a batch card's claimed *events* ("" = nothing to say about the batch);
        adds the batch kind, wake stamp and the listed cards' coverage to *wake*. *failed*: this
        sub's fail lines already earn the wake, the batch text only adds unreported results."""
        group = _batch_group(sub, batch)
        if group in self._batches_planned or not any(ev.kind in _BATCH_KINDS for ev in events):
            return ""
        members = self._batch_members(sub, batch)
        if not members:
            return ""
        done = [m for m in members if m["task"].status in _DONE_STATUSES]
        left = [m for m in members if m not in done]
        completed_at = max((int(ev.created_at) for ev in events if ev.kind == "completed"), default=0)
        if not left and completed_at and sub.get("delivery_mode") == "origin":
            if max(_int(m["delivery_metadata"].get(DONE_WAKE_KEY)) for m in members) >= completed_at:
                return ""  # this completion already produced the all-done wake
            kind, reason = "origin_all_done", "all_done"
            listed = [(m, self._completed_id(m["task"])) for m in done]
            wake.records.extend((_sub_ref(m), {DONE_WAKE_KEY: completed_at}) for m in members)
        else:
            listed = self._unreported(done)
            if not listed or not (failed or (left and not any(self._can_move(m["task"]) for m in left))):
                return ""
            kind, reason = "" if failed else "origin_settled", "finished"
        if kind:
            wake.kinds.add(kind)
        self._batches_planned.add(group)
        for m, completed_id in listed[:_MAX_LISTED]:  # the cards whose handoff line the wake shows
            wake.cover(m["task_id"], _sub_ref(m), reason, [completed_id] if completed_id else [], batch)
        return self._batch_text(kind, len(done), len(members), [m["task"] for m, _ in listed],
                                [m["task"] for m in left])

    def _batch_text(self, kind: str, done: int, total: int, listed: list, left: list) -> str:
        """Headline of *kind* ("" = none, the text joins a fail wake), the *listed* finished tasks
        and, for a settled batch, the tasks *left* open."""
        lines = [t(f"gateway.kanban.origin.{kind}", done=done, total=total)] if kind else []
        if kind != "origin_all_done":
            lines.append(t("gateway.kanban.origin.finished_header"))
        lines += self._capped([self._finished_item(task) for task in listed])
        if kind == "origin_settled":
            lines.append(t("gateway.kanban.origin.left_header"))
            lines += self._capped([t("gateway.kanban.origin.left_item", title=_first_line(task.title, 120),
                                     status=task.status) for task in left])
        return "\n".join(lines)

    def _finished_item(self, task: Any) -> str:
        handoff = self._handoff(task)
        return t("gateway.kanban.origin.finished_item", title=_first_line(task.title, 120),
                 handoff=(" — " + handoff) if handoff else "")

    @staticmethod
    def _capped(items: list) -> list:
        """At most ``_MAX_LISTED`` *items*, then how many were left out."""
        hidden = len(items) - _MAX_LISTED
        return items if hidden <= 0 else [*items[:_MAX_LISTED], t("gateway.kanban.origin.more", count=hidden)]
