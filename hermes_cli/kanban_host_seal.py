"""Host-side approval ("seal") of each card that runs outside the worker sandbox.

A sandboxed worker can write ``kanban.db`` with plain SQL, so a row's tenant, skills and text prove
nothing about who chose them. The host therefore records what it approved in
``<hermes root>/kanban-approvals/<board>/<task id>.json``, a folder the sandbox binds read-only
(:func:`hermes_cli.kanban_sandbox.control_binds`), and the dispatcher and the gateway compare a card
that would run on the host with its record (``kanban.host_card_check``).

The host's own writers seal inside their write transaction. A writer that changes an existing card
goes through :func:`resealing`: it renews only an approval the card already had, so the host's triage
step cannot approve a forged card.

The seal covers neither the status nor the links, so :func:`start_refusal` reads three more records
next to it. Only host code writes or removes them. Together the four prove:

- seal, ``<task id>.json``: the host approved this text, project and skills.
- hold, ``holds/<task id>.json``: the host parked the card; what it waits for, and for a ``scheduled``
  card its wake plan. A card that SQL made ``ready`` still has it and does not start.
- finished, a hold of kind ``finished``: the host completed or archived the card. It does not run again
  until the host reopens it, and it releases the cards that wait for it.
- waits, ``waits/<task id>.json``: the parents the host must finish first, whatever the board says about
  their status or the link.

Not covered: a sandboxed parent with an assignee. It finishes itself in the sandbox, so its ``done``
looks like one another sandboxed worker wrote.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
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
STATUS_REFUSAL = "its status changed without a release by the host"
_STATUS_HOLD = f"Status hold: {STATUS_REFUSAL}. It was waiting for:"
_PARENT_REFUSAL = "the host did not finish its parent"
_PARENT_HOLD = f"Status hold: {_PARENT_REFUSAL}:"
FINISHED = "finished"
_ALSO_WAITING = "\nIt was also waiting for:"
_CARD_ID = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,99}")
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
    if not _CARD_ID.fullmatch(task_id or ""):
        raise ValueError(f"not a card id: {task_id!r}")
    return _root() / APPROVALS_DIR / board / f"{task_id}.json"


def _digest(board: str, task: Task) -> str:
    content = {"board": board, "id": task.id, "title": task.title or "", "body": task.body or "",
               "tenant": task.tenant or "", "skills": sorted(task.skills or ()),
               "completion_contract": task.completion_contract or "",
               "workspace_kind": task.workspace_kind or "", "workspace_path": task.workspace_path or ""}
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


def _is_sandboxed() -> bool:
    return os.environ.get(SANDBOX_ENV) == SANDBOX_BWRAP


def _write_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".seal-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(record, fh)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


def seal(conn: sqlite3.Connection, task_id: str) -> bool:
    """Record the card as it is now (inside the caller's transaction) as approved for a host run, and
    its hold when it is parked without one. False when it stays sandboxed, and in the sandbox, where
    the folder is read-only."""
    from hermes_cli import kanban_db as kb

    task = kb.get_task(conn, task_id)
    if task is None or host_run_reason(task.tenant, task.skills) is None:
        return False
    if _is_sandboxed():
        logger.debug("%s not sealed: this process is sandboxed", task_id)
        return False
    board = _board_key(conn)
    _write_record(_seal_path(board, task.id), {
        "sha256": _digest(board, task), "sealed_at": int(time.time()),
        "writer": os.environ.get("HERMES_PROFILE") or "host"})
    _record_parked(conn, task)
    record_waits(conn, task_id)
    return True


def _hold_path(conn: sqlite3.Connection, task_id: str) -> Optional[Path]:
    """None for an id that names no file: such a card has no seal either, so :func:`refusal` stops it."""
    try:
        seal_path = _seal_path(_board_key(conn), task_id)
    except ValueError:
        return None
    return seal_path.parent / "holds" / seal_path.name


def read_hold(conn: sqlite3.Connection, task_id: str) -> Optional[dict]:
    """The host's hold of a parked card, or None. An unreadable record is a hold (fail closed)."""
    path = _hold_path(conn, task_id)
    if path is None:
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        logger.warning("hold record of %s unreadable; holding the card", task_id, exc_info=True)
        record = None
    return record if isinstance(record, dict) else {"kind": "blocked", "reason": "(its hold record is unreadable)"}


def record_hold(
    conn: sqlite3.Connection, task_id: str, kind: str, payload: dict, *, at: Optional[float] = None,
) -> None:
    """Record that the host parked a host-side card (``kind``: ``blocked`` | ``scheduled``), or finished a
    card (:func:`record_finished`); replaces an older hold. ``payload`` is that of the park's event
    (``reason``, ``until``, ``then``, ``wait``). Call inside the write transaction, after its UPDATE
    matched."""
    from hermes_cli import kanban_db as kb

    if _is_sandboxed():
        logger.debug("%s: no hold recorded, this process is sandboxed", task_id)
        return
    task, path = kb.get_task(conn, task_id), _hold_path(conn, task_id)
    if task is None or path is None:
        return
    # A card that stays in the sandbox needs no hold, but a host-side child may need the proof that it
    # finished. A hold it already has is replaced, never dropped: SQL may have changed the tenant only
    # for this moment.
    if host_run_reason(task.tenant, task.skills) is None and kind != FINISHED and not path.exists():
        return
    record = {key: payload.get(key) for key in ("reason", "until", "then", "wait")}
    _write_record(path, {"kind": kind, **record, "at": time.time() if at is None else at})


def record_finished(conn: sqlite3.Connection, task_id: str, *, archived: bool = False) -> None:
    """The host finished the card. An archived card keeps the question it was parked for, so an
    archived "no" stays a no."""
    waiting = _waiting_for(read_hold(conn, task_id)) if archived else ""
    record_hold(conn, task_id, FINISHED, {"reason": waiting or None})


def clear_hold(conn: sqlite3.Connection, task_id: str, *, kind: Optional[str] = None) -> None:
    """The host released the card: drop its hold (only one of ``kind``, when given). When the hold
    asked about a forged parent, the release accepts the board: only the parents still open count."""
    if _is_sandboxed():
        logger.debug("%s: hold not cleared, this process is sandboxed", task_id)
        return
    path, hold = _hold_path(conn, task_id), read_hold(conn, task_id)
    if path is None or hold is None or (kind is not None and hold.get("kind") != kind):
        return
    path.unlink(missing_ok=True)
    if _waiting_for(hold).startswith(_PARENT_HOLD):
        record_waits(conn, task_id, replace=True)


def forget(conn: sqlite3.Connection, task_id: str) -> None:
    """The host deleted the card. The seal goes first: without its hold, a row that SQL inserts again
    with the same text would start."""
    path = _hold_path(conn, task_id)
    if _is_sandboxed() or path is None:
        return
    board = path.parent.parent
    for record in (board / path.name, path, board / "waits" / path.name):
        record.unlink(missing_ok=True)


def _waits_path(conn: sqlite3.Connection, task_id: str) -> Optional[Path]:
    """None as for :func:`_hold_path`."""
    path = _hold_path(conn, task_id)
    return None if path is None else path.parent.parent / "waits" / path.name


def read_waits(conn: sqlite3.Connection, task_id: str) -> list[str]:
    """Parents the host must finish before this card starts. Unreadable: a parent nobody can finish."""
    path = _waits_path(conn, task_id)
    if path is None:
        return []
    try:
        return [str(p) for p in json.loads(path.read_text(encoding="utf-8-sig"))["parents"]]
    except FileNotFoundError:
        return []
    except (OSError, ValueError, KeyError, TypeError):
        logger.warning("wait record of %s unreadable; holding the card", task_id, exc_info=True)
        return ["(its wait record is unreadable)"]


def record_waits(conn: sqlite3.Connection, task_id: str, *, replace: bool = False) -> None:
    """Add the open parents of a host-side card that only the host can finish (``replace``: drop the
    recorded ones the board no longer shows as open)."""
    from hermes_cli import kanban_db as kb

    task, path = kb.get_task(conn, task_id), _waits_path(conn, task_id)
    if _is_sandboxed() or task is None or path is None or host_run_reason(task.tenant, task.skills) is None:
        return
    old = read_waits(conn, task_id)
    new = [] if replace else list(old)
    for pid, _status in kb.unsatisfied_parents(conn, task_id):
        parent = kb.get_task(conn, pid)
        # A sandboxed parent finishes itself in the sandbox, where it can write no record. One that is
        # blocked with no assignee (a decision card) runs nowhere: only the host can finish it.
        if pid not in new and parent is not None and (
                host_run_reason(parent.tenant, parent.skills) is not None
                or (parent.status == "blocked" and not parent.assignee)):
            new.append(pid)
    _write_waits(path, old, new)


def drop_wait(conn: sqlite3.Connection, parent_id: str, child_id: str) -> None:
    """The host removed the link, or deleted the parent."""
    path = _waits_path(conn, child_id)
    if _is_sandboxed() or path is None:
        return
    old = read_waits(conn, child_id)
    _write_waits(path, old, [p for p in old if p != parent_id])


def _write_waits(path: Path, old: list[str], new: list[str]) -> None:
    """Skips an unchanged list, so :func:`drop_wait` leaves an unreadable record as it is."""
    if not new:
        path.unlink(missing_ok=True)
    elif new != old:
        _write_record(path, {"parents": new})


def _record_parked(conn: sqlite3.Connection, task: Task) -> None:
    """Hold of a card that is parked and has none, from its row and events: a card created parked, one
    moved out of the sandbox, one parked before holds existed. A card the failure breaker blocked
    last is left out, sticky trips too: a trip records no hold, and the host may undo it by itself
    (``recompute_ready``, ``release_outage_blocks``)."""
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_schedule import park_payload, row_plan

    if host_run_reason(task.tenant, task.skills) is None or read_hold(conn, task.id) is not None:
        return
    if task.status == "scheduled":
        plan = row_plan(conn, task.id, task.scheduled_until, task.scheduled_then)
        record_hold(conn, task.id, "scheduled", park_payload(plan.reason, plan.until, plan.then, plan.unit),
                    at=plan.since)
    elif task.status == "blocked":
        row = conn.execute("SELECT kind, payload FROM task_events WHERE task_id = ? AND kind IN "
                           "('blocked', 'unblocked', 'gave_up') ORDER BY id DESC LIMIT 1", (task.id,)).fetchone()
        if row is None or row["kind"] != "blocked":
            return
        reason = kb._json_dict(row["payload"]).get("reason")
        if reason == "initial_status":
            reason = "a release by hand (it was created blocked; its body says why)"
        record_hold(conn, task.id, "blocked", {"reason": reason})


def _waiting_for(hold: Optional[dict]) -> str:
    """What a held card was parked for, without the wrapper of an earlier status hold."""
    from hermes_cli.kanban_db_schedule import format_until

    if hold is None:
        return ""
    reason = str(hold.get("reason") or "").removeprefix(_STATUS_HOLD).strip()
    if hold.get("kind") == FINISHED:
        return str(hold.get("reason") or "") or "a reopen by the host (it was finished)"
    if hold.get("kind") == "scheduled":
        until = format_until(hold.get("until"))
        return f"its wake date{' ' + until if until else ''}{': ' + reason if reason else ''}"
    return reason or "(no reason recorded)"


def _labelled(label: str, text: str) -> str:
    """Several lines start on their own line, so an ``Ask:`` line stays one."""
    return f"{label}{chr(10) if chr(10) in text else ' '}{text}"


def start_refusal(conn: sqlite3.Connection, task: Task) -> Optional[str]:
    """Why the host must not start this card, on one line: :func:`refusal`, its hold is still there, or
    the host did not finish a parent it waits for."""
    reason = refusal(conn, task)
    if reason is not None or _sandbox_is_off() or host_run_reason(task.tenant, task.skills) is None:
        return reason
    if read_hold(conn, task.id) is not None:
        return STATUS_REFUSAL
    unfinished = [p for p in read_waits(conn, task.id) if (read_hold(conn, p) or {}).get("kind") != FINISHED]
    return f"{_PARENT_REFUSAL}: {', '.join(unfinished)}" if unfinished else None


def gate_refusal(conn: sqlite3.Connection, task: Task) -> Optional[str]:
    """Why this process must not run the card's test command (its completion contract), else None.
    ``warn`` records the event and lets it run. Call outside a write transaction."""
    if _is_sandboxed() or _sandbox_is_off():
        return None
    mode = check_mode()
    if mode == CHECK_OFF:
        return None
    if host_run_reason(task.tenant, task.skills) is None:
        reason: Optional[str] = "this card belongs in the worker sandbox; its test command must not run on the host"
    else:
        reason = refusal(conn, task)
    if reason is not None and mode == CHECK_WARN:
        _record_missing(conn, task.id, reason)
        return None
    return reason


@contextlib.contextmanager
def resealing(conn: sqlite3.Connection, task_id: str) -> Iterator[None]:
    """Around a change to a field of :func:`_digest`, inside the write transaction: seal the new
    content only if the card needed no approval, or had one, before the change."""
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


def _block_reason(conn: sqlite3.Connection, task_id: str, refused: str) -> str:
    """Block reason of a card the check stopped. It keeps the question the card was parked for: a yes
    to the sandbox question must not answer that one unseen."""
    waiting = _waiting_for(read_hold(conn, task_id))
    if refused == STATUS_REFUSAL:
        return _labelled(_STATUS_HOLD, waiting)
    if refused.startswith(_PARENT_REFUSAL):  # start_refusal looks at the parents only when there is no hold
        return f"Status hold: {refused}"
    if waiting.startswith(HOLD_PREFIX):
        waiting = waiting.partition(_ALSO_WAITING)[2].strip()
    return hold_reason(refused) + (_labelled(_ALSO_WAITING, waiting) if waiting else "")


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
    reason = start_refusal(conn, task) if task is not None else None
    if reason is None:
        return None
    if mode == CHECK_WARN:
        if not dry_run:
            _record_missing(conn, task_id, reason)
        return None
    if not dry_run:
        kb.block_task(conn, task_id, reason=_block_reason(conn, task_id, reason), kind="needs_input",
                      dispatcher_hold=True)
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
    or was, held for MB (a ``Sandbox hold:`` line in its body or newest block reason) is skipped.
    A card without them also gets its hold, its wait record and, when a finished card has a seal, its
    ``finished`` record. The board is taken as it is: a parent that is ``done`` now counts as finished."""
    from hermes_cli import kanban_db as kb

    sealed: list[str] = []
    held: list[str] = []
    with kb.write_txn(conn):
        ids = [r["id"] for r in conn.execute(
            "SELECT id FROM tasks WHERE status NOT IN ('done', 'archived') ORDER BY created_at, id")]
        for task_id in ids:
            task = kb.get_task(conn, task_id)
            if task is None:
                continue
            if refusal(conn, task) is None:
                if not dry_run:
                    _record_parked(conn, task)
                    record_waits(conn, task_id)
                continue
            row = conn.execute("SELECT payload FROM task_events WHERE task_id = ? AND kind IN "
                               "('blocked', 'block_loop_detected') ORDER BY id DESC LIMIT 1", (task_id,)).fetchone()
            if has_hold_line(task.body) or has_hold_line(kb._json_dict(kb._row_get(row, "payload")).get("reason")):
                held.append(task_id)
                continue
            if not dry_run:
                seal(conn, task_id)
            sealed.append(task_id)
        if not dry_run:
            _record_finished_existing(conn)
    return sealed, held


def _record_finished_existing(conn: sqlite3.Connection) -> None:
    """Finished cards from before the ``finished`` record. One without a seal cannot start anyway."""
    for row in conn.execute("SELECT id FROM tasks WHERE status IN ('done', 'archived')").fetchall():
        path = _hold_path(conn, row["id"])
        if path is not None and (path.parent.parent / path.name).exists() and read_hold(conn, row["id"]) is None:
            record_finished(conn, row["id"])
