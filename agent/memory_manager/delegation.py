"""Fork: the parent's memory recall for the children it delegates to (they run with no provider)."""

from __future__ import annotations

import logging
import time

from agent.memory_context import sanitize_context
from agent.memory_provider import MemoryProvider, spawn_context_thread

logger = logging.getLogger(__name__)

# Not the per-turn note, which calls recall authoritative: a child must stay free to look things up.
_NOTE = ("[System note: The following is memory recalled by the parent agent for this task, NOT new user input. "
         "It may be stale or incomplete — use it as leads, and verify anything you act on.]")


def recall_for_goals(providers: list[MemoryProvider], goals: list[str], *, timeout: float) -> list[str]:
    """Every provider's ``delegation_context`` for every goal, concurrently under one deadline, fenced per goal.

    The threads are not registered with the prefetch gate: a slow child recall must not make the parent
    skip its own next prefetch. An answer that lands after the deadline is dropped."""
    found: dict[tuple[int, int], str] = {}

    def _run(key: tuple[int, int], provider: MemoryProvider, goal: str) -> None:
        try:
            found[key] = provider.delegation_context(goal) or ""
        except Exception as exc:  # health: allow BLE001 -- plugin boundary: a child spawn never fails on memory
            logger.warning("Memory provider '%s' delegation recall failed; child gets no block: %r",
                           provider.name, exc, exc_info=True)

    threads = []
    for i, goal in enumerate(goals):
        for j, provider in enumerate(providers if goal.strip() else []):
            thread = spawn_context_thread(_run, name=f"memory-delegation-{provider.name}-{i}",
                                          args=((i, j), provider, goal))
            thread.start()
            threads.append((thread, provider))
    deadline = time.monotonic() + timeout
    for thread, provider in threads:
        thread.join(max(0.0, deadline - time.monotonic()))
        if thread.is_alive():
            logger.info("Memory provider '%s' delegation recall timed out after %.1fs; child gets no block",
                        provider.name, timeout)
    landed = dict(found)
    return [_fence("\n\n".join(text for (at, _), text in sorted(landed.items()) if at == i and text.strip()))
            for i in range(len(goals))]


def _fence(recall: str) -> str:
    clean = sanitize_context(recall).strip()
    return f"<memory-context>\n{_NOTE}\n\n{clean}\n</memory-context>" if clean else ""
