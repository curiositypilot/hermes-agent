"""Which of the board's shared records a sandboxed Kanban worker may change: its own card's only.

Attachments (``kanban/attachments/<card>``, ``kanban/boards/<board>/attachments/<card>``) and intake
folders (``data/intake/<intake>``: the spec a later card follows) are read by other cards, some of which
run outside the sandbox. A sandboxed worker reads all of them and writes its own (:func:`own_records`,
bound by :func:`record_binds`). A new intake has no folder to write yet, so a sandboxed worker leaves it in
``data/intake-new/<intake>`` and the host moves it over (:func:`adopt_drops`) before it starts any card.

``~/.hermes/scripts/intake_pipeline.py`` writes and reads the intake folders. The rest of ``data`` is
read-only, except what a worker's plugins write (``kanban_sandbox.data_binds``).
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import secrets
import shutil
import sqlite3
import stat
import time
from pathlib import Path
from typing import Any, Iterable, Optional

logger = logging.getLogger(__name__)

INTAKE_LOCK = ".file.lock"  # intake_pipeline.py `file` holds it: one filer at a time, sandboxed or not
DROP_FILES = ("existing-change.diff", "plan.json", "intake.json")
DROP_MAX_BYTES = 25 * 1024 * 1024
# How long a stage card waits for the intake's `file` command to write the record that names it.
FILING_GRACE_SECONDS = 600
_CARD_ID = re.compile(r"t_[0-9a-f]+")
_STAGE_KEY = re.compile(r"intake:(t_[0-9a-f]+):\w+")
_STAGES = ("lreview", "impl", "closeout")
_OPEN_FOLDER = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
# O_NONBLOCK: opening a fifo someone planted must not hang the host.
_OPEN_FILE = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)


def _attachment_roots(hermes_root: Path) -> list[Path]:
    """The attachments folder of every live board (``boards/_archived`` is read-only as a whole)."""
    kanban = hermes_root / "kanban"
    named = [b / "attachments" for b in sorted((kanban / "boards").glob("*"))  # glob: no error when it is missing
             if b.is_dir() and not b.is_symlink() and b.name != "_archived"]
    return [kanban / "attachments", *named]


def record_binds(hermes_root: Path, own: Iterable[Path]) -> list[str]:
    """Every card's attachments and every intake folder read-only, then the card's ``own`` folders back.

    Goes right after ``scratch_workspace_binds``, which makes ``kanban`` and each board a mount point:
    a read-only folder inside a plain writable one could be renamed away. ``data`` comes first, read-only
    with its own short writable list (``data_binds``). Raises ``SandboxUnavailable`` for a link in place of any of these
    folders or the lock file, and for an ``own`` folder that is not directly inside one of them.
    """
    from hermes_cli.kanban_sandbox import SandboxUnavailable, _plain_folder, data_binds

    intake, drops = hermes_root / "data" / "intake", hermes_root / "data" / "intake-new"
    roots = [*_attachment_roots(hermes_root), intake]
    own = list(own)
    for folder in own:
        if folder.parent not in roots or folder.name == "..":
            raise SandboxUnavailable(f"{folder} is not a card's own folder")
    binds = data_binds(hermes_root)
    for folder in (drops, *roots, *own):
        _plain_folder(folder)
    lock = intake / INTAKE_LOCK
    if lock.is_symlink() or (lock.exists() and not lock.is_file()):
        raise SandboxUnavailable(f"{lock} is not a regular file")
    try:
        lock.touch()
    except OSError as exc:
        raise SandboxUnavailable(f"{lock} cannot be created: {exc}") from exc
    for flag, paths in (("--bind", (drops,)), ("--ro-bind", roots), ("--bind", (*own, lock))):
        for path in paths:
            binds += [flag, str(path), str(path)]
    return binds


def own_records(hermes_root: Path, task_id: Optional[str], board: Optional[str]) -> list[Path]:
    """The record folders the card may write: its attachments and, for an intake's stage card, that
    intake's folder. Raises ``SandboxUnavailable`` while the intake is still being filed (the start is retried).
    """
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_sandbox import SandboxUnavailable

    if not task_id:
        return []
    if task_id != os.path.basename(task_id) or task_id.startswith("."):
        raise SandboxUnavailable(f"not a card id: {task_id!r}")
    own = [kb.task_attachments_dir(task_id, board=board)]
    if own[0].parent not in _attachment_roots(hermes_root):  # HERMES_KANBAN_ATTACHMENTS_ROOT points elsewhere
        logger.warning("kanban sandbox: %s is outside the hermes root, so it stays read-only", own[0])
        own = []
    folder = _own_intake(hermes_root, kb.kanban_db_path(board=board), task_id)
    return own if folder is None else [*own, folder]


def _own_intake(hermes_root: Path, db: Path, task_id: str) -> Optional[Path]:
    """The intake folder ``task_id`` works on, or None.

    The card's row only says where to look: a worker can change it with SQL. What counts is the record in the
    intake's folder, which only that intake's own cards and the host can write.
    """
    from hermes_cli.kanban_sandbox import SandboxUnavailable, host_run_reason

    if not db.is_file():
        return None
    with contextlib.closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True, timeout=10)) as conn:
        row = conn.execute("SELECT idempotency_key FROM tasks WHERE id = ?", (task_id,)).fetchone()
        key = _STAGE_KEY.fullmatch(str(row[0] or "")) if row else None
        if key is None:
            return None
        intake = key.group(1)
        filed = conn.execute("SELECT created_at FROM tasks WHERE id = ?", (intake,)).fetchone()
    folder = hermes_root / "data" / "intake" / intake
    filing, plan = _read_record(folder, "intake.json"), _read_record(folder, "plan.json")
    if not any((record or {}).get(stage) == task_id for record in (filing, plan) for stage in _STAGES):
        if filing is None and filed and time.time() - (filed[0] or 0) < FILING_GRACE_SECONDS:
            raise SandboxUnavailable(f"intake {intake} is still being filed: {folder / 'intake.json'} is missing")
        logger.warning("kanban sandbox: %s starts without write access to %s: its records do not name the card",
                       task_id, folder)
        return None
    # The host would follow a spec the sandbox can change. This holds for the implementation card itself
    # too: a worker could move that card into a sandboxed tenant with SQL, run it, and move it back.
    plan = plan or {}
    impl = plan.get("impl") or (filing or {}).get("impl")
    reason = host_run_reason(plan.get("impl_tenant"), plan.get("skills") or ()) if impl else None
    if reason:
        logger.warning("kanban sandbox: %s starts without write access to %s: its implementation %s runs on "
                       "the host (%s)", task_id, folder, impl, reason)
        return None
    return folder


def require_filed(hermes_root: Path, task: Any) -> None:
    """For a card that runs on the host: raise ``SandboxUnavailable`` while its intake is still being filed.
    A file the card writes to the intake's folder first would keep the drop out for good (:func:`_adopt`).

    ``file`` creates the stage card just before the record, so the card's own age is the limit.
    """
    from hermes_cli.kanban_sandbox import SandboxUnavailable

    key = _STAGE_KEY.fullmatch(str(getattr(task, "idempotency_key", None) or ""))
    if key is None or time.time() - (task.created_at or 0) >= FILING_GRACE_SECONDS:
        return
    folder = hermes_root / "data" / "intake" / key.group(1)
    if _read_record(folder, "intake.json") is None:
        raise SandboxUnavailable(f"intake {folder.name} is still being filed: {folder / 'intake.json'} is missing")


def _read_regular(name: str, folder_fd: int) -> Optional[bytes]:
    """The bytes of a regular file in ``folder_fd``; None when it is missing, ValueError for anything else."""
    try:
        fd = os.open(name, _OPEN_FILE, dir_fd=folder_fd)
    except FileNotFoundError:
        return None
    with os.fdopen(fd, "rb") as fh:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"{name} is not a regular file")
        data = fh.read(DROP_MAX_BYTES + 1)
    if len(data) > DROP_MAX_BYTES:
        raise ValueError(f"{name} is over {DROP_MAX_BYTES} bytes")
    return data


def _read_folder(name: str | Path, names: Iterable[str], *, dir_fd: Optional[int] = None) -> dict[str, bytes]:
    """The files of ``names`` that exist in the folder; no link is followed."""
    fd = os.open(name, _OPEN_FOLDER, dir_fd=dir_fd)
    try:
        found = {n: _read_regular(n, fd) for n in names}
    finally:
        os.close(fd)
    return {n: data for n, data in found.items() if data is not None}


def _parse(data: bytes, name: str) -> dict[str, Any]:
    try:
        record = json.loads(data)
    except RecursionError as exc:
        raise ValueError(f"{name} is nested too deeply") from exc
    if not isinstance(record, dict):
        raise ValueError(f"{name} is not a JSON object")
    return record


def _read_record(folder: Path, name: str) -> Optional[dict[str, Any]]:
    """``folder/name`` as a dict; None when it is missing or unusable."""
    try:
        data = _read_folder(folder, [name]).get(name)
        return None if data is None else _parse(data, name)
    except (OSError, ValueError):
        return None


def adopt_drops(hermes_root: Path, *, intake: Optional[Path] = None) -> list[str]:
    """Host only: move each new intake from ``data/intake-new`` to ``data/intake``; the ids moved.

    Sandboxed workers write the drops, so a bad one is logged and left alone, never raised.
    """
    from hermes_cli.kanban_sandbox import SANDBOX_BWRAP, SANDBOX_ENV

    if os.environ.get(SANDBOX_ENV) == SANDBOX_BWRAP:
        return []
    intake = intake or hermes_root / "data" / "intake"
    drops = intake.with_name("intake-new")
    try:
        drops_fd = os.open(drops, _OPEN_FOLDER)
    except FileNotFoundError:
        return []
    except OSError as exc:
        logger.warning("kanban sandbox: new intakes not adopted, %s: %s", drops, exc)
        return []
    adopted = []
    try:
        for name in sorted(os.listdir(drops_fd)):
            if not _CARD_ID.fullmatch(name):
                continue  # `file` is still writing this one, or it is no intake
            try:
                if _adopt(name, drops_fd, intake):
                    adopted.append(name)
            except (OSError, ValueError) as exc:
                logger.warning("kanban sandbox: new intake %s not adopted: %s", drops / name, exc)
                continue
            shutil.rmtree(name, ignore_errors=True, dir_fd=drops_fd)
    except OSError as exc:  # the folder cannot be listed; every card start comes through here
        logger.warning("kanban sandbox: new intakes not adopted, %s: %s", drops, exc)
    finally:
        os.close(drops_fd)
    return adopted


def _adopt(name: str, drops_fd: int, intake: Path) -> bool:
    """Move one drop's files to ``intake/name``; False when they are there already.

    The folder appears whole, by one rename, which fails on a folder that holds anything. So a drop never
    overwrites, never writes through a link, and cannot add an ``intake.json`` that names a new owner to an
    older intake that has none.
    """
    files = _read_folder(name, DROP_FILES, dir_fd=drops_fd)
    if "intake.json" not in files:
        raise ValueError("it has no intake.json")
    for record in ("intake.json", "plan.json"):
        if record in files and _parse(files[record], record).get("intake") != name:
            raise ValueError(f"its {record} is for another intake")
    intake.mkdir(parents=True, exist_ok=True)
    stage = intake / f".adopt-{name}-{secrets.token_hex(4)}"
    stage.mkdir()
    try:
        for filename, data in files.items():
            (stage / filename).write_bytes(data)
        os.rename(stage, intake / name)
    except OSError:
        # Adopted before, and only the removal of the drop is missing (or another host process was faster).
        with contextlib.suppress(OSError, ValueError):
            if _read_folder(intake / name, ["intake.json"]).get("intake.json") == files["intake.json"]:
                return False
        raise
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return True
