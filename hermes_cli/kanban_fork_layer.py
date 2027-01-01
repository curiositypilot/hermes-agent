"""Card fields this fork adds to the board: ``complexity``, ``data_class`` and ``scheduled_then``.

The board's own modules call in here with one line each; the dispatcher half is
``kanban_fork_dispatch``. ``_kb`` is reached late-bound (import-cycle breaking).
"""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from typing import Any, Iterable, Optional

# NULL = unlabeled; the estimator never assigns XL.
VALID_COMPLEXITIES = ("S", "M", "L", "XL")
_COMPLEXITY_ALIASES = {"SMALL": "S", "MEDIUM": "M", "LARGE": "L", "XLARGE": "XL", "X-LARGE": "XL"}
SCHEDULE_MODES = ("start", "ask")

FORK_COLUMNS = (
    ("complexity", "complexity TEXT"),
    ("data_class", "data_class TEXT"),
    ("scheduled_then", "scheduled_then TEXT"),
)


def normalize_complexity(value: Optional[str]) -> Optional[str]:
    """``S``/``M``/``L``/``XL`` (any case, long names accepted); empty or ``none`` = unlabeled.
    Anything else raises, so a typo never silently routes a card as unlabeled."""
    raw = str(value or "").strip().upper()
    if raw in {"", "NONE", "-", "NULL"}:
        return None
    raw = _COMPLEXITY_ALIASES.get(raw, raw)
    if raw in VALID_COMPLEXITIES:
        return raw
    raise ValueError(f"complexity must be one of {', '.join(VALID_COMPLEXITIES)} (or none), got {value!r}")


def normalize_then(then: Optional[str], deadline: Optional[int]) -> Optional[str]:
    """What a dated card does when it comes due. None = the board's own behaviour (start)."""
    mode = str(then or "").strip().lower() or None
    if mode is None:
        return None
    if mode not in SCHEDULE_MODES:
        raise ValueError(f"then must be one of {', '.join(SCHEDULE_MODES)}, got {then!r}")
    if deadline is None:
        raise ValueError("then needs a wake time (until)")
    return mode


@dataclass(frozen=True)
class CardFields:
    """The fork's ``create_task`` arguments, validated before any write."""

    complexity: Optional[str]
    data_class: Optional[str]
    deadline: Optional[int]
    then: Optional[str]

    @classmethod
    def parse(
        cls, complexity: Optional[str], data_class: Optional[str], until: Optional[str],
        then: Optional[str], *, parked: bool,
    ) -> CardFields:
        from hermes_cli.kanban_db_schedule import resolve_deadline

        deadline = resolve_deadline(None, until)
        if deadline is not None and parked:
            raise ValueError("a dated card cannot also start in triage or blocked")
        return cls(
            normalize_complexity(complexity), str(data_class or "").strip().lower() or None,
            deadline, normalize_then(then, deadline),
        )

    def store(
        self, conn: sqlite3.Connection, task_id: str, parents: Iterable[str], creator_task_id: Optional[str],
        tenant: Optional[str],
    ) -> None:
        """Write the fields on the card just inserted (caller's txn). The data class is never
        looser than a parent's (no parents: than the creating card's); a conflict raises and rolls
        the card back."""
        from agent.provider_policy import inherit_data_class
        from hermes_cli import kanban_db as _kb

        sources = [task for task_id_ in (tuple(parents) or (creator_task_id,))
                   if task_id_ and (task := _kb.get_task(conn, task_id_)) is not None]
        # Nothing named or inherited: no policy read, so a broken config still takes the card
        # (the dispatcher resolves its class and fails closed there).
        data_class = inherit_data_class(
            {"id": task_id, "data_class": self.data_class, "tenant": tenant}, sources,
        ) if self.data_class or sources else None
        if self.complexity or data_class:
            conn.execute(
                "UPDATE tasks SET complexity = ?, data_class = ? WHERE id = ?",
                (self.complexity, data_class, task_id))
        if self.deadline is not None:
            conn.execute(
                "UPDATE tasks SET status = 'scheduled', scheduled_until = ?, scheduled_then = ? WHERE id = ?",
                (self.deadline, self.then, task_id))
            _kb._append_event(conn, task_id, "scheduled", {
                "reason": None, "scheduled_until": self.deadline, "then": self.then})


def set_complexity(
    conn: sqlite3.Connection, task_id: str, complexity: Optional[str], *, source: str = "user",
) -> bool:
    """Set (empty or ``none`` clears) the size label; applies on the next dispatch. ``source``
    (``user`` | ``estimator``) stays on the event so auto-labels are distinguishable."""
    from hermes_cli import kanban_db as _kb

    label = normalize_complexity(complexity)
    return _kb._set_task_override(
        conn, task_id, "UPDATE tasks SET complexity = ? WHERE id = ?", (label,),
        "complexity_set", {"complexity": label, "source": source},
        ("complexity",), archived_msg="cannot set complexity",
    )


def _park_reason(conn: sqlite3.Connection, task_id: str) -> Optional[str]:
    row = conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'scheduled' "
        "ORDER BY id DESC LIMIT 1", (task_id,)).fetchone()
    try:
        reason = json.loads(row["payload"] or "{}").get("reason") if row else None
    except (ValueError, AttributeError):
        return None
    return reason if isinstance(reason, str) else None


def wake_due_asks(conn: sqlite3.Connection, now: int) -> int:
    """Hand every due ``then=ask`` card to the user: ``blocked`` as ``needs_input``, never to a
    worker. One whose parents are still open keeps waiting. Runs in the caller's write txn."""
    from hermes_cli import kanban_db as _kb

    rows = conn.execute(
        "SELECT id, scheduled_until FROM tasks WHERE status = 'scheduled' "
        "AND scheduled_until <= ? AND scheduled_then = 'ask'", (now,)).fetchall()
    woken = 0
    for row in rows:
        task_id, deadline = row["id"], _kb._to_epoch(row["scheduled_until"])
        if not _kb._parents_satisfied(conn, task_id):
            continue
        _kb._reclaim_dangling_run(
            conn, task_id, statuses=("scheduled",), now=now, note="invariant recovery on scheduled wake")
        day = time.strftime("%Y-%m-%d", time.localtime(deadline))
        why = _park_reason(conn, task_id)
        conn.execute(
            "UPDATE tasks SET status = 'blocked', block_kind = 'needs_input', scheduled_until = NULL, "
            "scheduled_then = NULL, current_run_id = NULL, consecutive_failures = 0, "
            "last_failure_error = NULL WHERE id = ?", (task_id,))
        _kb._append_event(conn, task_id, "blocked", {
            "reason": f"Scheduled for {day}, now due" + (f": {why}" if why else ". Start it?"),
            "kind": "needs_input", "status": "blocked", "deadline": deadline, "automatic": True})
        woken += 1
    return woken


def describe_card(task: Any) -> list[tuple[str, str]]:
    """``(label, value)`` lines ``kanban show`` prints for the model pin and the fork's fields."""
    provider = f" (provider: {task.provider_override})" if task.provider_override else ""
    out = [("model", task.model_override and f"{task.model_override}{provider}"), ("complexity", task.complexity), ("data-class", task.data_class)]
    if task.scheduled_until:
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(task.scheduled_until))
        out.append(("scheduled", f"{when}, then {task.scheduled_then or 'start'}"))
    return [(label, value) for label, value in out if value]
