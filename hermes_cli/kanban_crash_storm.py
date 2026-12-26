"""Crash-storm detection for the kanban dispatcher: many cards dying on one error at once."""

from __future__ import annotations

import re
import sqlite3

# Distinct cards that must share an error before a crash counts as systemic.
_SYSTEMIC_CRASH_CARDS = 3


def _error_fingerprint(error_text: str) -> str:
    """Normalize an error message (strip PIDs, timestamps) so same-root-cause errors group."""
    fp = re.sub(r'\bpid \d+\b', 'pid N', error_text[:80])
    fp = re.sub(r'\b\d{10,}\b', '<TS>', fp)
    return fp.lower().strip()


def systemic_fingerprints(conn: sqlite3.Connection, crash_details: list, since: float) -> set[str]:
    """Fingerprints that crashed at least three distinct cards after ``since``.

    Counted over time, not per tick, so the dispatch interval does not change how
    easily a storm trips. ``crash_details`` (this tick's crashes) always count, even
    when the tick took longer than the window.
    """
    cards: dict[str, set[str]] = {}
    recent = conn.execute(
        "SELECT task_id, error FROM task_runs "
        "WHERE outcome = 'crashed' AND ended_at > ? AND error IS NOT NULL",
        (since,),
    ).fetchall()
    this_tick = [(tid, dead.error_text) for tid, _, _, dead in crash_details]
    for tid, error in [*map(tuple, recent), *this_tick]:
        cards.setdefault(_error_fingerprint(error), set()).add(tid)
    return {fp for fp, tids in cards.items() if len(tids) >= _SYSTEMIC_CRASH_CARDS}
