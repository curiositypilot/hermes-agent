"""Origin stall detector: one ``origin_stalled`` event per stall episode of a chat-started card.

A card a gateway chat created carries an ``origin`` notify sub (``hermes_cli/kanban_origin.py``).
The notifier reacts only to events, so a card that sits ``ready`` with no claim (usually a
``quota_hold``), or runs long with no progress, stays silent until someone asks. The dispatcher
tick calls :func:`detect_origin_stalls` (it owns the board write lock and already reads holds);
the notifier's origin planner (``gateway/kanban_watchers_origin.py``) turns the event into a wake.

Episodes, each written at most once (``payload["episode"]``):

- ``ready``: unclaimed and ready for ``stall_ready_minutes``, measured from the newest
  ``created|promoted|unblocked|reclaimed`` event, or from the end of a run that put the card back
  in ``ready`` after it (crash, rate limit). Fires inside a budget hold too (quota mode, headroom,
  ``tier_exhausted``), but waiting for a free worker slot (in-flight cap) is queueing, not a stall:
  the clock restarts at the first other hold after it. Safety net: a card held behind the cap, or
  flipping between the cap and other holds, still stalls once ready for ``stall_queued_minutes``.
- ``running``: the run is ``stall_running_minutes`` old and quiet for ``stall_quiet_minutes``.
  Progress is a comment, a heartbeat with a note, a review request, or a child card. Workers
  auto-heartbeat every minute, so a bare heartbeat is not progress.

``origin_fail`` children are out of scope: their ``blocked``/``gave_up`` already wake the chat.
"""
from __future__ import annotations

import logging
import sqlite3
import time
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger(__name__)

STALL_EVENT = "origin_stalled"
_READY_KINDS = ("created", "promoted", "unblocked", "reclaimed")
_HOLD_KINDS = ("routing_held", "respawn_guarded")
_NOTE_LIMIT = 160


@dataclass(frozen=True)
class StallSettings:
    enabled: bool = True
    ready_seconds: int = 30 * 60
    running_seconds: int = 60 * 60
    quiet_seconds: int = 30 * 60
    queued_seconds: int = 720 * 60


def stall_settings(user_config: Any) -> StallSettings:
    """``kanban.origin_push`` stall keys; missing or invalid values keep the defaults."""
    kanban = (user_config or {}).get("kanban") if isinstance(user_config, dict) else None
    section = (kanban or {}).get("origin_push") if isinstance(kanban, dict) else None
    section = section if isinstance(section, dict) else {}

    def seconds(key: str, default: int) -> int:
        try:
            value = float(section.get(key, default))
        except (TypeError, ValueError):
            return default * 60
        return int(value * 60) if value > 0 else default * 60

    return StallSettings(
        enabled=bool(section.get("enabled", True)),
        ready_seconds=seconds("stall_ready_minutes", 30),
        running_seconds=seconds("stall_running_minutes", 60),
        quiet_seconds=seconds("stall_quiet_minutes", 30),
        queued_seconds=seconds("stall_queued_minutes", 720),
    )


def _clip(text: Any) -> Optional[str]:
    line = " ".join(str(text or "").split())
    if not line:
        return None
    return line if len(line) <= _NOTE_LIMIT else line[: _NOTE_LIMIT - 1] + "…"


def _ready_holds(conn: sqlite3.Connection, task_id: str,
                 since: int) -> tuple[Optional[int], Optional[str], Optional[int]]:
    """``(clock, hold, retry_at)`` from the card's hold rows at or after *since*. *clock* is when the
    wait stopped being plain queueing: *since* with no queue hold, None while the newest row is one,
    else the row right after the last one. *hold* is the newest row as text, *retry_at* the epoch
    that row says it lifts at (None when it does not say)."""
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_routing import is_queue_hold

    clock: Optional[int] = since
    payload: dict = {}
    marks = ",".join("?" * len(_HOLD_KINDS))
    for row in conn.execute(
        f"SELECT kind, payload, created_at FROM task_events WHERE task_id = ? AND kind IN ({marks}) "
        "AND created_at >= ? ORDER BY id", (task_id, *_HOLD_KINDS, since),
    ):
        payload = kb._json_dict(row["payload"])
        if row["kind"] == "routing_held" and is_queue_hold(payload):
            clock = None
        elif clock is None:
            clock = int(row["created_at"])
    hold = ": ".join(str(p) for p in (payload.get("reason"), payload.get("note")) if p) or None
    retry_at = payload.get("retry_at")
    return clock, hold, retry_at if type(retry_at) is int else None


def _ready_stall(conn: sqlite3.Connection, task_id: str, now: int, s: StallSettings) -> Optional[dict]:
    marks = ",".join("?" * len(_READY_KINDS))
    ready = conn.execute(
        f"SELECT id, created_at FROM task_events WHERE task_id = ? AND kind IN ({marks}) "
        "ORDER BY id DESC LIMIT 1", (task_id, *_READY_KINDS),
    ).fetchone()
    if ready is None:
        return None
    since, episode = int(ready["created_at"]), f"ready:{ready['id']}"
    # A run that ended after the ready event (crash, rate limit) put the card back in ready.
    run = conn.execute(
        "SELECT id, ended_at FROM task_runs WHERE task_id = ? AND ended_at IS NOT NULL "
        "AND ended_at >= ? ORDER BY ended_at DESC, id DESC LIMIT 1", (task_id, since),
    ).fetchone()
    if run is not None:
        since, episode = int(run["ended_at"]), f"ready:{ready['id']}:{run['id']}"
    if now - since < s.ready_seconds:
        return None
    clock, hold, retry_at = _ready_holds(conn, task_id, since)
    if now - since < s.queued_seconds and (clock is None or now - clock < s.ready_seconds):
        return None
    stall = {"stall": "ready", "since": since, "minutes": (now - since) // 60, "hold": hold,
             "episode": episode}
    return stall if retry_at is None else {**stall, "retry_at": retry_at}


def _last_progress(conn: sqlite3.Connection, task_id: str, run_id: int, since: int) -> tuple[int, Optional[str]]:
    """``(timestamp, text)`` of the newest progress signal at or after *since*; (0, None) when none."""
    from hermes_cli import kanban_db as kb

    candidates: list[tuple[int, Optional[str]]] = []
    for row in conn.execute(
        "SELECT kind, payload, created_at FROM task_events WHERE task_id = ? AND created_at >= ? "
        "AND (kind = 'review_requested' OR (kind = 'heartbeat' AND (run_id IS NULL OR run_id = ?))) "
        "ORDER BY id DESC", (task_id, since, run_id),
    ):
        payload = kb._json_dict(row["payload"])
        text = payload.get("note") if row["kind"] == "heartbeat" else payload.get("summary") or "review requested"
        if row["kind"] == "heartbeat" and not str(text or "").strip():
            continue
        candidates.append((int(row["created_at"]), _clip(text)))
        break
    comment = conn.execute(
        "SELECT body, created_at FROM task_comments WHERE task_id = ? AND created_at >= ? "
        "ORDER BY created_at DESC, id DESC LIMIT 1", (task_id, since),
    ).fetchone()
    if comment is not None:
        candidates.append((int(comment["created_at"]), _clip(comment["body"])))
    child = conn.execute(
        "SELECT t.title, t.created_at FROM task_links l JOIN tasks t ON t.id = l.child_id "
        "WHERE l.parent_id = ? AND t.created_at >= ? ORDER BY t.created_at DESC LIMIT 1", (task_id, since),
    ).fetchone()
    if child is not None:
        candidates.append((int(child["created_at"]), _clip(f"filed card: {child['title']}")))
    return max(candidates, key=lambda c: c[0], default=(0, None))


def _running_stall(conn: sqlite3.Connection, task_id: str, run_id: Optional[int], now: int,
                   s: StallSettings) -> Optional[dict]:
    if not run_id:
        return None
    run = conn.execute(
        "SELECT started_at FROM task_runs WHERE id = ? AND ended_at IS NULL", (run_id,),
    ).fetchone()
    if run is None:
        return None
    started = int(run["started_at"])
    if now - started < s.running_seconds:
        return None
    progress_at, note = _last_progress(conn, task_id, run_id, started)
    quiet = now - max(started, progress_at)
    if quiet < s.quiet_seconds:
        return None
    return {"stall": "running", "since": started, "minutes": (now - started) // 60,
            "quiet_minutes": quiet // 60, "run_id": run_id, "last_note": note,
            "episode": f"run:{run_id}"}


def _episode_written(conn: sqlite3.Connection, task_id: str, episode: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM task_events WHERE task_id = ? AND kind = ? AND json_extract(payload, '$.episode') = ? "
        "LIMIT 1", (task_id, STALL_EVENT, episode),
    ).fetchone() is not None


def detect_origin_stalls(conn: sqlite3.Connection, *, now: Optional[float] = None,
                         cfg: Optional[dict] = None) -> list[tuple[str, str]]:
    """Append one ``origin_stalled`` event per new stall episode; returns ``[(task_id, stall)]``
    with stall ``ready`` or ``running``. *cfg* is the user config (default: the loaded config).
    Opens its own write txn only when there is something to write; call OUTSIDE any write txn."""
    from hermes_cli import kanban_db as kb

    if cfg is None:
        from hermes_cli.config import load_config_readonly
        cfg = load_config_readonly()
    settings = stall_settings(cfg)
    if not settings.enabled:
        return []
    at = int(time.time() if now is None else now)
    rows = conn.execute(
        "SELECT DISTINCT t.id, t.status, t.claim_lock, t.current_run_id FROM tasks t "
        "JOIN kanban_notify_subs s ON s.task_id = t.id "
        "WHERE s.delivery_mode = 'origin' AND t.status IN ('ready', 'running') ORDER BY t.id",
    ).fetchall()
    found: list[tuple[str, dict]] = []
    for row in rows:
        if row["status"] == "ready":
            payload = None if row["claim_lock"] else _ready_stall(conn, row["id"], at, settings)
        else:
            payload = _running_stall(conn, row["id"], row["current_run_id"], at, settings)
        if payload is not None and not _episode_written(conn, row["id"], payload["episode"]):
            found.append((row["id"], payload))
    if not found:
        return []
    written: list[tuple[str, str]] = []
    with kb.write_txn(conn):
        for task_id, payload in found:
            if _episode_written(conn, task_id, payload["episode"]):
                continue
            kb._append_event(conn, task_id, STALL_EVENT, payload, run_id=payload.get("run_id"))
            written.append((task_id, payload["stall"]))
    return written


def tick_origin_stalls(conn: sqlite3.Connection, *, dry_run: bool) -> list[tuple[str, str]]:
    """Dispatcher-tick entry: skipped on a dry run; a failure is logged, never costs the tick."""
    if dry_run:
        return []
    try:
        return detect_origin_stalls(conn)
    except (sqlite3.Error, OSError):  # board busy/locked or config unreadable: next tick retries
        logger.exception("kanban dispatcher: origin stall pass failed")
        return []
