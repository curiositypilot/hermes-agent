"""Hold streaks: a held card's hold event is written once per streak, not once per tick.

The dispatcher re-checks a held ready/review card every tick. Writing its hold event each
time buried the card's real events under one row per minute (~1440 a day, intake t_6190ed34).
A streak lasts while the newest event outside :data:`_HOLD_STREAK_NOISE` is the same hold.

Split out of ``hermes_cli.kanban_db_dispatch``; ``kanban_db`` is late-imported (cycle).
"""

from __future__ import annotations

import os
import sqlite3
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Optional

if TYPE_CHECKING:
    from hermes_cli.kanban_db_dispatch import DispatchResult
    from hermes_cli.kanban_routing import RouteDecision

# Kinds that do not end a hold streak. An unknown future kind is absent on
# purpose: an allowlist fails safe (an extra row, never a missing hold).
_HOLD_STREAK_NOISE = frozenset({
    "commented", "heartbeat", "linked", "unlinked", "attached", "edited",
    "terminal_worker_reaped",
    # Origin push bookkeeping (stall detector, notifier): a stall must not end the hold it reports.
    "origin_stalled", "origin_woken", "origin_unheard",
})

# RouteDecision.source -> guard reason for routes that hold the card (no
# failure counted; one ``routing_held`` event per hold streak).
# Streak ignores noise events; a changed reason, note or requested_tier writes a new hold.
_ROUTING_HOLD_REASONS = {"exhausted": "tier_exhausted", "quota_held": "quota_hold", "upkeep_held": "upkeep_hold"}


def _last_streak_event(conn: sqlite3.Connection, task_id: str) -> tuple[Optional[str], dict]:
    """``(kind, payload)`` of the newest event on the card outside ``_HOLD_STREAK_NOISE``."""
    from hermes_cli import kanban_db as _kb

    noise = tuple(sorted(_HOLD_STREAK_NOISE))
    last = conn.execute(
        "SELECT kind, payload FROM task_events "
        f"WHERE task_id = ? AND kind NOT IN ({','.join('?' * len(noise))}) ORDER BY id DESC LIMIT 1",
        (task_id, *noise),
    ).fetchone()
    return (None, {}) if last is None else (last["kind"], _kb._json_dict(last["payload"]))


def _record_respawn_guard(conn: sqlite3.Connection, task_id: str, reason: str) -> None:
    """``respawn_guarded`` once per streak (same reason; noise events ignored), so ``tail``
    shows why the card looks stuck without a row per tick. Read and append share one
    transaction: two dispatchers on a shared board cannot both open the streak."""
    from hermes_cli import kanban_db as _kb

    try:
        with _kb.write_txn(conn):
            kind, prev = _last_streak_event(conn, task_id)
            if kind != "respawn_guarded" or prev.get("reason") != reason:
                _kb._append_event(conn, task_id, "respawn_guarded", {"reason": reason})
    except sqlite3.Error:
        _kb._log.debug("kanban dispatch: could not record guard for %s", task_id, exc_info=True)


def _record_routing_hold(
    conn: sqlite3.Connection, task_id: str, route: Optional[RouteDecision],
    reason: str = "tier_exhausted",
) -> None:
    """``routing_held`` once per streak: same reason, note, tier and retry_at; noise events
    ignored. A changed ``retry_at`` is a new row: ``stranded_in_ready`` muting reads the newest
    one, so a stale earlier value would unmute while the card is still benched (t_d2cb1f25)."""
    from hermes_cli import kanban_db as _kb

    try:
        payload: dict[str, Any] = {"reason": reason}
        if route is not None:
            payload.update({k: v for k, v in route.event_payload().items()
                            if k in ("lane", "requested_tier", "skipped", "note")})
            if route.retry_at:
                payload["retry_at"] = int(route.retry_at)
        kind, prev = _last_streak_event(conn, task_id)
        if kind == "routing_held" and all(
            prev.get(k) == payload.get(k) for k in ("reason", "note", "requested_tier", "retry_at")
        ):
            return
        with _kb.write_txn(conn):
            _kb._append_event(conn, task_id, "routing_held", payload)
    except sqlite3.Error:
        _kb._log.debug("kanban routing: could not record hold for %s", task_id, exc_info=True)


def _record_guard(conn: sqlite3.Connection, result: DispatchResult, task_id: str, reason: str,
                  route: Optional[RouteDecision], *, dry_run: bool) -> None:
    """A row the tick skipped for *reason*: on ``result``, and (not on a dry run) as an event so
    ``hermes kanban tail`` shows why the task looks stuck, once per streak."""
    result.respawn_guarded.append((task_id, reason))
    held = {"quota_hold": result.quota_held, "upkeep_hold": result.upkeep_held}.get(reason)
    if held is not None and route is not None:
        held.append((task_id, route.note or "", int(route.retry_at) if route.retry_at else None))
    if dry_run:
        return
    if reason in _ROUTING_HOLD_REASONS.values():
        _record_routing_hold(conn, task_id, route, reason)
    else:
        _record_respawn_guard(conn, task_id, reason)


def _held_back(conn: sqlite3.Connection, result: DispatchResult, task_id: str, guard_reason: Optional[str],
               route: Optional[RouteDecision], *, dry_run: bool, board: Optional[str] = None) -> bool:
    """True when the row must not be claimed this tick: a respawn/routing guard, a card that would run on
    the host without the host's approval (a sandboxed worker can write the board with SQL), or a sandboxed
    card whose workspace is in no folder the host allows."""
    from hermes_cli.kanban_host_seal import hold_unsealed

    if guard_reason is not None:
        _record_guard(conn, result, task_id, guard_reason, route, dry_run=dry_run)
        return True
    reason = "host_seal_missing"
    if hold_unsealed(conn, task_id, dry_run=dry_run) is None:
        reason = _hold_workspace(conn, task_id, board, dry_run=dry_run)
    if reason is None:
        return False
    if reason == "sandbox_unavailable":  # the host's config, not the card: wait, do not block
        _record_guard(conn, result, task_id, reason, route, dry_run=dry_run)
    elif dry_run:
        result.respawn_guarded.append((task_id, reason))
    else:
        result.auto_blocked.append(task_id)
    return True


def _workspace_places(task: Any, board: Optional[str]) -> list[Path]:
    """Where the resolver would put the card's workspace, best guess first; [] when Hermes picks the
    place itself or the resolver refuses the value (missing, relative or no path at all) before it touches
    the disk. A worker can write the value: raising here would end the tick for every card of the board."""
    from hermes_cli import kanban_db as _kb

    named = task.workspace_path
    try:
        if not named and task.workspace_kind == "worktree":
            named = _kb.read_board_metadata(board or _kb.get_current_board()).get("default_workdir")
        path = Path(str(named or "").strip()).expanduser()  # RuntimeError: ``~`` of an unknown user
        os.path.realpath(path)  # ValueError: a NUL byte or a lone surrogate
    except (RuntimeError, ValueError):
        return []
    if not path.is_absolute():
        return []
    # A repo root only anchors the card's own worktree; the claim path checks where it really landed.
    return [path, path / ".worktrees" / task.id] if task.workspace_kind == "worktree" else [path]


def _hold_workspace(conn: sqlite3.Connection, task_id: str, board: Optional[str], *, dry_run: bool) -> Optional[str]:
    """Why a sandboxed card's workspace keeps it from starting, else None. ``workspace_refused`` blocks the
    card for MB: left to the spawn, it would count as a host problem and be retried forever."""
    from hermes_cli import kanban_db as _kb
    from hermes_cli.kanban_sandbox import SandboxUnavailable, WorkspaceRefused, check_card_workspace

    task = _kb.get_task(conn, task_id)
    if task is None:
        return None
    try:
        check_card_workspace(task, *_workspace_places(task, board))
    except WorkspaceRefused as exc:
        if not dry_run:
            _kb.block_task(conn, task_id, reason=_workspace_hold_reason(task, exc.folder), kind="needs_input",
                           dispatcher_hold=True)
        return "workspace_refused"
    except SandboxUnavailable as exc:
        _kb._log.warning("kanban dispatch: %s waits, the sandbox config is refused: %s", task_id, exc)
        return "sandbox_unavailable"
    return None


def _resolve_allowed_workspace(claimed: Any, board: Optional[str]) -> tuple[Path, Optional[str]]:
    """``(workspace, branch)`` of a claimed card, made on disk and checked again on the real place: a
    worktree can land in a parent repo, and the row may have changed since :func:`_held_back`."""
    from hermes_cli import kanban_db_workspace as _kbw
    from hermes_cli.kanban_sandbox import check_card_workspace

    branch = None
    if claimed.workspace_kind == "worktree":
        workspace, branch = _kbw._resolve_worktree_workspace(claimed, board=board)
    else:
        workspace = _kbw.resolve_workspace(claimed, board=board)
    check_card_workspace(claimed, Path(workspace))
    return workspace, branch


def _workspace_hold_reason(task: Any, folder: Path) -> str:
    """MB's yes/no, in the form of :func:`hermes_cli.kanban_sandbox.hold_for_host_run`. The folder and tenant
    are quoted: they come from the card, and a line break in one must not add a line of its own."""
    tenant = task.tenant or ""
    return (f"Workspace hold: card {task.id} of project {tenant!r} would work in {str(folder)!r}, which is not "
            "on that project's list of allowed folders.\n"
            f"Ask: May sandboxed cards of project {tenant!r} work in and change {str(folder)!r}?\n"
            "Options: yes | no\n"
            "Why: A sandboxed worker can file or change a card, so a new folder needs your yes once.\n"
            f"Yes = add the folder to kanban.sandbox_workspaces for {tenant!r}, then unblock. No = archive.")


def describe_suppression(results: Iterable[Optional[DispatchResult]]) -> str:
    """One line naming why the tick(s) held ready work back, or ``""``.

    ``active_pr (1), rate_limited (1), memory_pressure (critical)``: respawn-guard
    reasons counted per task plus tick-level holds, for the "dispatcher stuck"
    warnings of the CLI daemon and embedded gateway dispatcher (#111910). Never
    ``reason=value``: the log redactor reads ``<word>_auth=<v>`` as a secret, so
    ``blocker_auth=1,`` reached the log as ``blocker_auth=***``.
    """
    counts: dict[str, int] = {}
    pressure: Optional[str] = None
    for res in results:
        if res is None:
            continue
        for _task_id, reason in res.respawn_guarded:
            counts[reason] = counts.get(reason, 0) + 1
        if res.rate_limited:
            counts["rate_limited"] = counts.get("rate_limited", 0) + len(res.rate_limited)
        if res.skipped_locked:
            counts["skipped_locked"] = counts.get("skipped_locked", 0) + 1
        if res.memory_pressure:
            pressure = res.memory_pressure
    parts = [f"{k} ({v})" for k, v in sorted(counts.items())]
    if pressure:
        parts.append(f"memory_pressure ({pressure})")
    return ", ".join(parts)


def quota_held_ids(results: Iterable[Optional[DispatchResult]], now: Optional[int] = None) -> frozenset[str]:
    """Ids the tick(s) held at the quota gate or behind queued priority 2+ work
    (``upkeep_held``) with a retry time still ahead.

    The "dispatcher stuck" probes skip these: a deliberate hold is not a
    dispatcher that fails to spawn (intake t_7933f77e). A hold with no
    ``retry_at``, or one already passed, is not exempt: stale quota data must
    still warn. ``tier_exhausted`` and cooldowns do not count.
    """
    now = int(time.time()) if now is None else now
    return frozenset(
        task_id
        for res in results if res is not None
        for task_id, _why, retry_at in (*res.quota_held, *res.upkeep_held)
        if isinstance(retry_at, int) and retry_at > now
    )
