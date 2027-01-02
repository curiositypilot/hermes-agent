"""A Kanban run's systemd scopes: their memory cap, and their end once the run is over.

``hermes-worker-kanban-<task>-run-<run>.scope`` holds the dispatcher's thin client. The agent turn
and every tool it starts run in the gateway's managed worker, in the same run's ``-turn`` scope:
that one bounds the work. A scope lives until its last process exits, so a background shell a
worker left behind would hold its scope, and itself, for days after the card was done: both
scopes are stopped once the run has ended.
"""

from __future__ import annotations

import logging
import re
import sqlite3
import time
from typing import Any, Mapping, Optional

from gateway.systemd_scope import (
    GatewayChildDispatch, RestartSafeScopeUnavailable, _stop_systemd_unit, list_systemd_user_scope_units,
    restart_safe_gateway_child_argv)
from persistence.core.errors import AuthorityRefusal

logger = logging.getLogger(__name__)

_RUN_SCOPE_UNIT = re.compile(r"hermes-worker-kanban-(t_[0-9a-f]+)-run-([0-9]+)(?:-turn)?\.scope")


def _worker_memory_setting(read) -> Any:
    from hermes_cli.config_backend import ConfigBackendUnavailable

    try:
        return ((read() or {}).get("kanban") or {}).get("worker_memory_max_mb")
    except (Exception, ConfigBackendUnavailable):  # health: allow BLE001 -- a config read must never block a spawn; ConfigBackendUnavailable is a SystemExit
        logger.warning("could not read kanban.worker_memory_max_mb", exc_info=True)
        return None


def configured_worker_memory_max_bytes() -> Optional[int]:
    """``kanban.worker_memory_max_mb`` in bytes: the active profile's, else the root profile's (whose
    gateway dispatches the board), else None for the scope's default bound, which is most of the RAM."""
    from hermes_cli.config import load_config_readonly
    from hermes_cli.config_effective import load_root_config

    for read in (load_config_readonly, load_root_config):
        raw = _worker_memory_setting(read)
        if raw is None:
            continue
        try:
            mib = 0 if isinstance(raw, bool) else int(raw)
        except (TypeError, ValueError):
            mib = 0
        if mib > 0:
            return mib * 1024 * 1024
        logger.warning("ignoring kanban.worker_memory_max_mb=%r: expected a positive integer (MiB)", raw)
    return None


def turn_dispatch(argv: list[str], card: Mapping[str, Any]) -> GatewayChildDispatch:
    """The managed worker's *argv* in its run's capped ``-turn`` scope; unchanged outside a supervised
    gateway. A supervised gateway that cannot create the scope refuses: never an uncapped turn."""
    try:
        return restart_safe_gateway_child_argv(
            argv, unit_suffix=f"kanban-{card['task_id']}-run-{card.get('run_id')}-turn",
            require_restart_safe_scope=True, memory_max_bytes=configured_worker_memory_max_bytes())
    except RestartSafeScopeUnavailable as exc:
        raise AuthorityRefusal("scope_unavailable", detail=str(exc)) from exc


def reap_ended_run_scopes(conn: sqlite3.Connection) -> list[str]:
    """Stop the scopes of every run on THIS board that ended more than the worker reap grace ago.

    Boards share one user manager, so a unit is stopped only when this board holds its exact
    (run, task) pair. Returns the stopped unit names."""
    from hermes_cli import kanban_db as _kb
    from hermes_cli.kanban_db_dispatch import TERMINAL_WORKER_REAP_GRACE_SECONDS

    cutoff = int(time.time()) - TERMINAL_WORKER_REAP_GRACE_SECONDS
    reaped: list[str] = []
    for unit in list_systemd_user_scope_units("hermes-worker-kanban-*-run-*.scope"):
        match = _RUN_SCOPE_UNIT.fullmatch(unit)
        if match is None:
            continue
        task_id, run_id = match.group(1), int(match.group(2))
        ended = conn.execute(
            "SELECT 1 FROM task_runs WHERE id = ? AND task_id = ? AND ended_at <= ?",
            (run_id, task_id, cutoff)).fetchone()
        if ended is None or not _stop_systemd_unit(unit):
            continue
        with _kb.write_txn(conn):
            _kb._append_event(conn, task_id, "run_scope_reaped", {"unit": unit, "run_id": run_id}, run_id=run_id)
        reaped.append(unit)
    return reaped
