"""``kanban comment-redact``: scrub a secret out of a stored ``task_comments`` row.

Comments are otherwise append-only, so a key pasted into one stayed in ``kanban.db`` and in
every worker context that renders the card. The event never records the removed text or the
pattern; the board connection runs with ``secure_delete=ON`` and a best-effort
``wal_checkpoint(TRUNCATE)`` pushes the old page image out of the ``-wal`` file.
"""
from __future__ import annotations

import re
import sqlite3
from typing import Optional

REDACTED = "[redacted]"


def redact_comment(
    conn: sqlite3.Connection, task_id: str, comment_id: int, *,
    pattern: Optional[str] = None, actor: str,
) -> dict:
    """Rewrite comment ``comment_id`` on ``task_id`` with secrets masked.

    ``pattern`` replaces each regex match with ``[redacted]``; without it the built-in secret
    patterns apply (``redact_review_value``, the policy completion summaries use). An unchanged
    body is a no-op (no write, no event), so re-running is safe."""
    from hermes_cli import kanban_db as kb

    rx = None
    if pattern is not None:
        try:
            rx = re.compile(pattern)
        except re.error as exc:
            raise ValueError(f"invalid --pattern: {exc}") from None
    with kb.write_txn(conn):
        row = conn.execute(
            "SELECT body FROM task_comments WHERE id = ? AND task_id = ?", (int(comment_id), task_id),
        ).fetchone()
        if row is None:
            raise ValueError(f"comment {comment_id} is not on task {task_id}")
        before = row["body"]
        after = rx.sub(REDACTED, before) if rx else kb.redact_review_value(before)
        if after == before:
            return {"changed": False, "before_len": len(before), "after_len": len(before)}
        conn.execute("UPDATE task_comments SET body = ? WHERE id = ?", (after, int(comment_id)))
        kb._append_event(conn, task_id, "comment_redacted", {
            "comment_id": int(comment_id), "actor": actor, "mode": "pattern" if rx else "auto",
            "before_len": len(before), "after_len": len(after),
        })
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
    except sqlite3.OperationalError:
        pass  # busy board: the next checkpoint overwrites the old frame
    return {"changed": True, "before_len": len(before), "after_len": len(after)}
