"""Fold window for async-delegation completions: one relay per burst, not one per unit.

A completion whose session still runs sibling delegation units waits (up to ``FOLD_WINDOW_S``)
so the watcher drains it together with the siblings' completions and renders ONE consolidated
turn (``_deliver_async_delegation_group``) — one message to the user instead of one per unit.
"""

import time
from typing import Optional

# Longest a completion waits for still-running siblings, counted from its first hold.
FOLD_WINDOW_S = 600.0
_HELD_SINCE = "_fold_held_since"


def _running_siblings(group: list[dict]) -> bool:
    from tools.async_delegation import _LIVE_STATES, _session_records
    first = group[0]
    parent = str(first.get("parent_session_id") or "")
    # The parent session id is the group key; session_key only when the event has no parent (it
    # survives /new, so it would also match a previous session's units).
    records = _session_records(_LIVE_STATES, "" if parent else str(first.get("session_key") or ""), "", parent)
    # The group's own units are still "finalizing" until their completion is published.
    own = {evt.get("delegation_id") for evt in group}
    return any(record.get("delegation_id") not in own for record in records)


def hold_for_siblings(group: list[dict], now: Optional[float] = None) -> bool:
    """Whether ``group`` (one session's completions) should wait for its running siblings.

    Never holds an interim per-task failure notice (an early warning by design) or an API-server
    delivery (``origin_session_id``: no model turn, so nothing to fold). Stamps the first hold on
    the events so the wait is capped at ``FOLD_WINDOW_S`` however often the group is requeued.
    """
    if not group or group[0].get("origin_session_id") or any(evt.get("task_failure_notice") for evt in group):
        return False
    now = time.monotonic() if now is None else now
    since = min(float(evt.get(_HELD_SINCE, now)) for evt in group)
    if now - since >= FOLD_WINDOW_S or not _running_siblings(group):
        return False
    for evt in group:
        evt[_HELD_SINCE] = since
    return True
