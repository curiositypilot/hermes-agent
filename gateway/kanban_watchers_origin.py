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
    ``timed_out`` stay silent (the dispatcher retries them).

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
    text: str
    kinds: set
    # (sub key dict, metadata patch) pairs for ``merge_notify_delivery_metadata``.
    records: list = field(default_factory=list)


def _first_line(text: Any, limit: int) -> str:
    line = (str(text or "").strip().splitlines() or [""])[0].strip()
    return line if len(line) <= limit else line[: limit - 1] + "…"


def _sub_ref(row: dict) -> dict:
    return {"task_id": row["task_id"], "platform": row["platform"], "chat_id": row["chat_id"],
            "thread_id": row.get("thread_id") or ""}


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
        """The wake this subscription's claimed *events* earn, or None (cursor just advances)."""
        if not self.settings.enabled:
            return None
        meta = sub.get("delivery_metadata") or {}
        fail_lines, kinds, records = self._plan_failures(sub, task, meta, events)
        batch_text = ""
        batch = meta.get("origin_batch")
        completed = [ev for ev in events if ev.kind == "completed"]
        if sub.get("delivery_mode") == "origin" and batch and completed:
            batch_text, batch_kind, batch_records = self._plan_batch(sub, batch, completed[-1])
            if batch_kind:
                kinds.add(batch_kind)
                records.extend(batch_records)
        if not kinds:
            return None
        parts = [p for p in (batch_text, *fail_lines) if p]
        text = "\n\n".join([t("gateway.kanban.origin.header"), *parts,
                            t("gateway.kanban.origin.guidance")])
        return OriginWake(text=text, kinds=kinds, records=records)

    def _plan_failures(self, sub: dict, task: Any, meta: dict, events: list) -> tuple:
        lines: list[str] = []
        kinds: set = set()
        patch: dict = {}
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
            reason = _first_line(payload.get("reason") or payload.get("error") or "", 300)
            lines.append(t(f"gateway.kanban.origin.fail_{ev.kind}", title=title,
                           reason=reason or t("gateway.kanban.origin.no_reason")))
            kinds.add(ev.kind)
            patch[FAIL_WAKE_PREFIX + ev.kind] = int(ev.created_at)
        records = [(_sub_ref(sub), patch)] if patch else []
        return lines, kinds, records

    def _plan_batch(self, sub: dict, batch: str, ev: Any) -> tuple:
        """(text, kind or "", records) for a batch card's completion event *ev*."""
        group = (sub["platform"], sub["chat_id"], sub.get("thread_id") or "", batch)
        if group in self._batches_planned:
            return "", "", []
        members = self._batch_members(sub, batch)
        if not members:
            return "", "", []
        now = int(ev.created_at)
        last_wake = max(_int(m["delivery_metadata"].get(LAST_WAKE_KEY)) for m in members)
        done = [m for m in members if m["task"].status in _DONE_STATUSES]
        if len(done) == len(members):
            last_done = max(_int(m["delivery_metadata"].get(DONE_WAKE_KEY)) for m in members)
            if last_done >= now:
                return "", "", []  # this completion already produced the all-done wake
            kind, patch = "origin_all_done", {LAST_WAKE_KEY: now, DONE_WAKE_KEY: now}
        else:
            opened = min(_int(m["task"].created_at) for m in members)
            if now - opened < self.settings.progress_min_open_seconds:
                return "", "", []
            if last_wake and now - last_wake < self.settings.progress_interval_seconds:
                return "", "", []
            kind, patch = "origin_progress", {LAST_WAKE_KEY: now}
        self._batches_planned.add(group)
        return self._batch_text(kind, members, done), kind, [(_sub_ref(m), patch) for m in members]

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
