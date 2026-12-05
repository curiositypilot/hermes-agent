"""Origin push: batch status wakes for cards a chat created (``delivery_mode`` origin/origin_fail).

``hermes kanban create`` run from a gateway chat turn subscribes that chat in ``origin`` mode
(``hermes_cli/kanban_origin.py``); a child of such a card inherits ``origin_fail``. Neither mode
ever sends the passive per-card ping. The notifier asks :class:`OriginPlanner` whether a claimed
batch of events earns a wake of the origin session:

(a) a batch card completes and every card of its batch (same chat + ``origin_batch``) is done
    or archived -> one all-done wake;
(b) a batch card completes, the batch is still open, at least ``progress_min_open_minutes``
    old, and its last wake was at least ``progress_interval_minutes`` ago (or never) -> one
    progress wake;
(c) ``gave_up`` / ``block_loop_detected`` / ``blocked`` / ``origin_stalled`` on a batch card or
    an ``origin_fail`` child -> wake now, once per card per kind per 24 h. ``crashed`` and
    ``timed_out`` stay silent (the dispatcher retries them). ``origin_stalled`` events
    (``hermes_cli/kanban_db_origin_stall.py``) of one batch claimed in the same tick share one wake.

After every accepted wake each card it covered gets an ``origin_woken`` event
``{"reason": <fail kind>|"all_done"|"progress", "event_ids": [...], "batch": <origin_batch>}``,
so other readers (the orchestrator brief) can skip what the chat already heard.

Decisions use the triggering event's timestamp, so a gateway catching up after downtime decides
exactly as it would have live. Wake times are written to the subscriptions' delivery metadata
(no schema change) only after the wake was accepted, so a rewound delivery re-decides cleanly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from agent.i18n import t

ORIGIN_MODES = frozenset({"origin", "origin_fail"})
FAIL_KINDS = ("gave_up", "block_loop_detected", "blocked", "origin_stalled")
FAIL_REPEAT_SECONDS = 24 * 3600
_DONE_STATUSES = frozenset({"done", "archived"})
# Delivery-metadata keys (scalar values only: ``_encode_notify_delivery_metadata``).
LAST_WAKE_KEY = "origin_last_wake"
DONE_WAKE_KEY = "origin_done_wake"
FAIL_WAKE_PREFIX = "origin_fail_wake_"
_MAX_LISTED = 12


@dataclass(frozen=True)
class OriginSettings:
    enabled: bool = True
    progress_min_open_seconds: int = 30 * 60
    progress_interval_seconds: int = 45 * 60


def origin_settings(user_config: Any) -> OriginSettings:
    """``kanban.origin_push`` from *user_config*; missing or invalid values keep the defaults."""
    section = (((user_config or {}).get("kanban") or {}).get("origin_push") or {}) \
        if isinstance(user_config, dict) else {}
    if not isinstance(section, dict):
        section = {}

    def minutes(key: str, default: int) -> int:
        try:
            value = float(section.get(key, default))
        except (TypeError, ValueError):
            return default * 60
        return int(value * 60) if value >= 0 else default * 60

    return OriginSettings(
        enabled=bool(section.get("enabled", True)),
        progress_min_open_seconds=minutes("progress_min_open_minutes", 30),
        progress_interval_seconds=minutes("progress_interval_minutes", 45),
    )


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


def _stall_reason(payload: dict) -> str:
    """\"waiting to start for N min (<hold>)\" or \"running N min, no update for Q min; last note: …\"."""
    if payload.get("stall") == "running":
        note = _first_line(payload.get("last_note") or "", 160)
        return t("gateway.kanban.origin.stall_running", minutes=_int(payload.get("minutes")),
                 quiet=_int(payload.get("quiet_minutes")),
                 note=t("gateway.kanban.origin.stall_note", note=note) if note else "")
    hold = _first_line(payload.get("hold") or "", 160)
    return t("gateway.kanban.origin.stall_ready", minutes=_int(payload.get("minutes")),
             hold=t("gateway.kanban.origin.stall_hold", hold=hold) if hold else "")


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
        completed = [ev for ev in events if ev.kind == "completed"]
        if sub.get("delivery_mode") == "origin" and batch and completed:
            wake.parts.append(self._plan_batch(wake, sub, batch, completed[-1]))
        if not wake.kinds:
            return None
        wake.parts = [p for p in (*wake.parts, *fail_lines) if p]
        group = (sub["platform"], sub["chat_id"], sub.get("thread_id") or "", batch)
        if wake.kinds == {"origin_stalled"} and batch and group in self._stall_wakes:
            self.absorbed_into = self._stall_wakes[group]
            self.absorbed_into.absorb(wake)
            return None  # this card's stall rides on the batch's wake planned earlier this tick
        if "origin_stalled" in wake.kinds and batch:
            self._stall_wakes.setdefault(group, wake)
        return wake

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
            reason = (_stall_reason(payload) if ev.kind == "origin_stalled"
                      else _first_line(payload.get("reason") or payload.get("error") or "", 300))
            lines.append(t(f"gateway.kanban.origin.fail_{ev.kind}", title=title,
                           reason=reason or t("gateway.kanban.origin.no_reason")))
            kinds.add(ev.kind)
            event_ids.append(ev.id)
            patch[FAIL_WAKE_PREFIX + ev.kind] = int(ev.created_at)
        if patch:
            wake.kinds |= kinds
            wake.records.append((_sub_ref(sub), patch))
            first = next(k for k in FAIL_KINDS if k in kinds)
            wake.cover(sub["task_id"], _sub_ref(sub), first, event_ids, meta.get("origin_batch"))
        return lines

    def _plan_batch(self, wake: OriginWake, sub: dict, batch: str, ev: Any) -> str:
        """Batch text for a batch card's completion event *ev* ("" = no batch wake); adds the
        batch kind, wake stamps and the done cards' coverage to *wake*."""
        group = (sub["platform"], sub["chat_id"], sub.get("thread_id") or "", batch)
        if group in self._batches_planned:
            return ""
        members = self._batch_members(sub, batch)
        if not members:
            return ""
        now = int(ev.created_at)
        last_wake = max(_int(m["delivery_metadata"].get(LAST_WAKE_KEY)) for m in members)
        done = [m for m in members if m["task"].status in _DONE_STATUSES]
        if len(done) == len(members):
            last_done = max(_int(m["delivery_metadata"].get(DONE_WAKE_KEY)) for m in members)
            if last_done >= now:
                return ""  # this completion already produced the all-done wake
            kind, patch = "origin_all_done", {LAST_WAKE_KEY: now, DONE_WAKE_KEY: now}
        else:
            opened = min(_int(m["task"].created_at) for m in members)
            if now - opened < self.settings.progress_min_open_seconds:
                return ""
            if last_wake and now - last_wake < self.settings.progress_interval_seconds:
                return ""
            kind, patch = "origin_progress", {LAST_WAKE_KEY: now}
        self._batches_planned.add(group)
        wake.kinds.add(kind)
        wake.records.extend((_sub_ref(m), patch) for m in members)
        reason = kind.removeprefix("origin_")
        for m in done[:_MAX_LISTED]:  # the cards whose handoff line the wake shows
            completed_id = self._completed_id(m["task"])
            wake.cover(m["task_id"], _sub_ref(m), reason, [completed_id] if completed_id else [], batch)
        return self._batch_text(kind, members, done)

    def _batch_text(self, kind: str, members: list, done: list) -> str:
        lines = [t(f"gateway.kanban.origin.{kind}", done=len(done), total=len(members))]
        for m in done[:_MAX_LISTED]:
            handoff = self._handoff(m["task"])
            title = _first_line(m["task"].title, 120)
            lines.append(t("gateway.kanban.origin.finished_item", title=title,
                           handoff=(" — " + handoff) if handoff else ""))
        left = [m for m in members if m not in done]
        if left:
            lines.append(t("gateway.kanban.origin.left_header"))
            for m in left[:_MAX_LISTED]:
                lines.append(t("gateway.kanban.origin.left_item", title=_first_line(m["task"].title, 120),
                               status=m["task"].status))
        hidden = max(len(done) - _MAX_LISTED, 0) + max(len(left) - _MAX_LISTED, 0)
        if hidden:
            lines.append(t("gateway.kanban.origin.more", count=hidden))
        return "\n".join(lines)
