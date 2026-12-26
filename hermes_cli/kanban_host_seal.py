"""Host-side approval ("seal") of each card that runs outside the worker sandbox.

A sandboxed worker can write ``kanban.db`` with plain SQL, so a row's tenant, skills and text prove
nothing about who chose them. The host therefore records what it approved in
``<hermes root>/kanban-approvals/<board>/<task id>.json``, a folder the sandbox binds read-only
(:func:`hermes_cli.kanban_sandbox.control_binds`), and the dispatcher and the gateway compare a card
that would run on the host with its record (``kanban.host_card_check``).

The host's own writers seal inside their write transaction. A writer that changes an existing card
goes through :func:`resealing`: it renews only an approval the card already had, so the host's triage
step cannot approve a forged card.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import sqlite3
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Iterator, Optional

from hermes_cli.kanban_sandbox import (
    _OFF_VALUES, APPROVALS_DIR, SANDBOX_BWRAP, SANDBOX_ENV, host_run_reason,
)

if TYPE_CHECKING:
    from hermes_cli.kanban_db import Task

logger = logging.getLogger(__name__)

HOLD_PREFIX = "Sandbox hold:"
CHECK_OFF, CHECK_WARN, CHECK_ENFORCE = "off", "warn", "enforce"


def _root() -> Path:
    from hermes_constants import get_default_hermes_root

    return get_default_hermes_root()


def _kanban_cfg() -> dict:
    """``kanban`` of the root ``config.yaml``, as :func:`kanban_sandbox.host_run_reason` reads it."""
    from hermes_cli.config import read_user_config_raw

    return read_user_config_raw(_root() / "config.yaml").get("kanban") or {}


def check_mode() -> str:
    """``kanban.host_card_check``; an unreadable config or an unknown value is ``enforce``."""
    try:
        raw = _kanban_cfg().get("host_card_check")
    except Exception:  # health: allow BLE001 -- fail closed: any failure enforces; the full error is logged
        logger.warning("kanban.host_card_check unreadable; enforcing", exc_info=True)
        return CHECK_ENFORCE
    mode = CHECK_OFF if raw is None or raw is False else str(raw).strip().lower()  # YAML 1.1: bare off = False
    if mode not in (CHECK_OFF, CHECK_WARN, CHECK_ENFORCE):
        logger.warning("kanban.host_card_check=%r is not off|warn|enforce; enforcing", raw)
        return CHECK_ENFORCE
    return mode


def _sandbox_is_off() -> bool:
    try:
        raw = _kanban_cfg().get("sandbox")
    except Exception:  # health: allow BLE001 -- fail closed: host_run_reason logs the same failure in full
        return False
    return raw is None or raw is False or str(raw).strip().lower() in _OFF_VALUES


def _board_key(conn: sqlite3.Connection) -> str:
    """Slug of the board *conn* has open, from the database file itself: the caller's idea of the
    current board may be another one. A database outside the board layout gets a key from its path."""
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import _main_db_file

    db = Path(_main_db_file(conn) or ":memory:").resolve()
    if db == (kb.kanban_home() / "kanban.db").resolve():
        return kb.DEFAULT_BOARD
    if db.name == "kanban.db" and db.parent.parent == kb.boards_root().resolve():
        return db.parent.name
    return "db-" + hashlib.sha256(str(db).encode("utf-8", "surrogateescape")).hexdigest()[:16]


def _seal_path(board: str, task_id: str) -> Path:
    # A row written with SQL may hold any id; it must not name a file outside the board's folder.
    if not task_id or task_id != os.path.basename(task_id) or task_id.startswith("."):
        raise ValueError(f"not a card id: {task_id!r}")
    return _root() / APPROVALS_DIR / board / f"{task_id}.json"


def _digest(board: str, task: Task) -> str:
    content = {"board": board, "id": task.id, "title": task.title or "", "body": task.body or "",
               "tenant": task.tenant or "", "skills": sorted(task.skills or ())}
    return hashlib.sha256(json.dumps(content, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def is_sealed(conn: sqlite3.Connection, task: Task) -> bool:
    board = _board_key(conn)
    try:
        record = json.loads(_seal_path(board, task.id).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return False
    return isinstance(record, dict) and record.get("sha256") == _digest(board, task)


def refusal(conn: sqlite3.Connection, task: Task) -> Optional[str]:
    """Why the host must not run this card, on one line; None when it stays in the sandbox,
    ``kanban.sandbox`` is off, or its seal matches. Independent of ``host_card_check``."""
    reason = host_run_reason(task.tenant, task.skills)
    if reason is None or _sandbox_is_off() or is_sealed(conn, task):
        return None
    return f"{reason}, and the host has no approval of this card's current text"


def seal(conn: sqlite3.Connection, task_id: str) -> bool:
    """Record the card as it is now (inside the caller's transaction) as approved for a host run.
    False when it stays sandboxed, and in the sandbox, where the folder is read-only."""
    from hermes_cli import kanban_db as kb

    task = kb.get_task(conn, task_id)
    if task is None or host_run_reason(task.tenant, task.skills) is None:
        return False
    if os.environ.get(SANDBOX_ENV) == SANDBOX_BWRAP:
        logger.debug("%s not sealed: this process is sandboxed", task_id)
        return False
    board = _board_key(conn)
    path = _seal_path(board, task.id)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"sha256": _digest(board, task), "sealed_at": int(time.time()),
              "writer": os.environ.get("HERMES_PROFILE") or "host"}
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".seal-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(record, fh)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise
    return True


@contextlib.contextmanager
def resealing(conn: sqlite3.Connection, task_id: str) -> Iterator[None]:
    """Around a change to a card's title, body, tenant or skills, inside the write transaction: seal
    the new text only if the card needed no approval, or had one, before the change."""
    from hermes_cli import kanban_db as kb

    before = kb.get_task(conn, task_id)
    approved = before is not None and refusal(conn, before) is None
    yield
    if approved:
        seal(conn, task_id)


def hold_reason(reason: str) -> str:
    """Block reason of a refused card: MB's yes/no, in the ask contract of ``hold_for_host_run``."""
    return (f"{HOLD_PREFIX} {reason}.\n"
            "Ask: May this card run outside the worker sandbox, with access to your keys and files?\n"
            "Options: yes | no\n"
            "Why: Its text or project changed without the host's approval; a sandboxed worker can do that.\n"
            "Yes = `hermes kanban unblock <id> --approve-host-run`, after reading the card. No = archive.")


def has_hold_line(text: Optional[str]) -> bool:
    return any(line.startswith(HOLD_PREFIX) for line in (text or "").splitlines())


def hold_unsealed(conn: sqlite3.Connection, task_id: str, *, dry_run: bool) -> Optional[str]:
    """The dispatcher's check before a claim: the refusal when the card must not start, else None.

    ``enforce`` blocks the card for MB; ``warn`` records one ``host_seal_missing`` event per streak
    and lets it start; a dry run writes nothing."""
    from hermes_cli import kanban_db as kb

    mode = check_mode()
    if mode == CHECK_OFF:
        return None
    task = kb.get_task(conn, task_id)
    reason = refusal(conn, task) if task is not None else None
    if reason is None:
        return None
    if mode == CHECK_WARN:
        if not dry_run:
            _record_missing(conn, task_id, reason)
        return None
    if not dry_run:
        kb.block_task(conn, task_id, reason=hold_reason(reason), kind="needs_input", dispatcher_hold=True)
    return reason


def approve_and_unblock(conn: sqlite3.Connection, task_id: str) -> bool:
    """MB's yes: seal the parked card as it is now, then unblock it. False when it is not parked."""
    from hermes_cli import kanban_db as kb

    with kb.write_txn(conn):
        task = kb.get_task(conn, task_id)
        if task is None or task.status not in ("blocked", "scheduled"):
            return False
        seal(conn, task_id)
    return kb.unblock_task(conn, task_id)


def _record_missing(conn: sqlite3.Connection, task_id: str, reason: str) -> None:
    """One event per streak: a new one only when the reason or the card's text changed."""
    from hermes_cli import kanban_db as kb

    with kb.write_txn(conn):
        task = kb.get_task(conn, task_id)
        if task is None:
            return
        payload = {"reason": reason, "sha256": _digest(_board_key(conn), task)}
        row = conn.execute("SELECT payload FROM task_events WHERE task_id = ? AND kind = 'host_seal_missing' "
                           "ORDER BY id DESC LIMIT 1", (task_id,)).fetchone()
        if row is None or kb._json_dict(row["payload"]) != payload:
            kb._append_event(conn, task_id, "host_seal_missing", payload)


def seal_existing(conn: sqlite3.Connection, *, dry_run: bool) -> tuple[list[str], list[str]]:
    """``(sealed, held)`` ids: seal every open host-side card without a matching seal. A card that is,
    or was, held for MB (a ``Sandbox hold:`` line in its body or newest block reason) is skipped."""
    from hermes_cli import kanban_db as kb

    sealed: list[str] = []
    held: list[str] = []
    with kb.write_txn(conn):
        ids = [r["id"] for r in conn.execute(
            "SELECT id FROM tasks WHERE status NOT IN ('done', 'archived') ORDER BY created_at, id")]
        for task_id in ids:
            task = kb.get_task(conn, task_id)
            if task is None or refusal(conn, task) is None:
                continue
            row = conn.execute("SELECT payload FROM task_events WHERE task_id = ? AND kind IN "
                               "('blocked', 'block_loop_detected') ORDER BY id DESC LIMIT 1", (task_id,)).fetchone()
            if has_hold_line(task.body) or has_hold_line(kb._json_dict(kb._row_get(row, "payload")).get("reason")):
                held.append(task_id)
                continue
            if not dry_run:
                seal(conn, task_id)
            sealed.append(task_id)
    return sealed, held
