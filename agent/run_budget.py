"""Remaining-time view of the optional per-run wall-clock budget (``--run-budget``).

The deadline itself comes from ``turn_preflight_gate.run_budget_deadline`` so the stream cut,
the preflight gate, the retry loop and the backoff sleep share one clock."""

from __future__ import annotations

import time
from typing import Any


def remaining_run_budget_seconds(agent: Any) -> float | None:
    """Seconds left before the run's deadline (never negative), or ``None`` with no active budget."""
    from agent.turn_preflight_gate import run_budget_deadline

    deadline = run_budget_deadline(agent)
    return None if deadline is None else max(0.0, deadline - time.time())


def run_budget_expired(agent: Any) -> bool:
    """Whether the run's deadline has passed."""
    remaining = remaining_run_budget_seconds(agent)
    return remaining is not None and remaining <= 0.0
