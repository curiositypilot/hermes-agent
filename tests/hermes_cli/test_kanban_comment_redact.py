"""Secrets in stored card comments: redacted on write, and ``comment-redact`` scrubs old rows.

Before this, ``task_comments`` was append-only and ``add_comment`` stored bodies verbatim, so a
pasted key stayed in ``kanban.db`` and reached every model that read the card (intake t_c087ea72).
Tokens are built at runtime so this file holds no secret-shaped literal.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pytest

from hermes_cli import kanban as kc
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc

TOKEN = "sk-" + "ant-" + "api03-" + "A" * 95


@pytest.fixture
def board(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for var in ("HERMES_KANBAN_DB", "HERMES_KANBAN_WORKSPACES_ROOT", "HERMES_KANBAN_HOME",
                "HERMES_KANBAN_BOARD", "HERMES_KANBAN_TASK", "HERMES_DELEGATED_CHILD_CONTEXT"):
        monkeypatch.delenv(var, raising=False)
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    conn = kbc.connect()
    try:
        yield conn
    finally:
        conn.close()


def _raw_comment(conn, task_id: str, body: str) -> int:
    with kb.write_txn(conn):
        kb._insert_comment(conn, task_id, "dashboard", body, int(time.time()))
    return conn.execute("SELECT max(id) FROM task_comments").fetchone()[0]


def _body(conn, comment_id: int) -> str:
    return conn.execute("SELECT body FROM task_comments WHERE id = ?", (comment_id,)).fetchone()[0]


def _redaction_events(conn, task_id: str) -> list:
    return [e for e in kb.list_events(conn, task_id) if e.kind == "comment_redacted"]


def test_add_comment_redacts_secret_and_keeps_plain_text(board):
    tid = kb.create_task(board, title="t")
    cid = kb.add_comment(board, tid, "dashboard", f"here is my key {TOKEN} thanks")
    assert TOKEN not in _body(board, cid)
    assert _body(board, cid).startswith("here is my key")

    for plain in ("see sk-ant- prefix docs; risk-assessment; task-ant-123", "a" * 8 + "0123456789abcdef" * 2):
        assert _body(board, kb.add_comment(board, tid, "bob", plain)) == plain


def test_redact_comment_auto_mode_is_idempotent_and_logs_one_event(board):
    tid = kb.create_task(board, title="t")
    cid = _raw_comment(board, tid, f"key: {TOKEN}")
    assert TOKEN in _body(board, cid)

    res = kb.redact_comment(board, tid, cid, actor="orchestrator")
    assert res["changed"] is True
    assert TOKEN not in _body(board, cid)
    events = _redaction_events(board, tid)
    assert len(events) == 1
    payload = events[0].payload
    assert payload["comment_id"] == cid and payload["mode"] == "auto"
    assert payload["actor"] == "orchestrator"
    assert TOKEN not in json.dumps(payload)

    assert kb.redact_comment(board, tid, cid, actor="orchestrator")["changed"] is False
    assert len(_redaction_events(board, tid)) == 1


def test_redact_comment_pattern_and_errors(board):
    tid = kb.create_task(board, title="t")
    other = kb.create_task(board, title="other")
    cid = _raw_comment(board, tid, "call ruben-12345 about ruben's bike")
    other_cid = _raw_comment(board, other, "ruben-999 on the other card")

    res = kb.redact_comment(board, tid, cid, pattern="ruben-[0-9]+", actor="mb")
    assert res["changed"] is True
    assert _body(board, cid) == "call [redacted] about ruben's bike"
    assert _redaction_events(board, tid)[0].payload["mode"] == "pattern"
    assert "ruben" not in json.dumps(_redaction_events(board, tid)[0].payload)

    with pytest.raises(ValueError, match="invalid --pattern"):
        kb.redact_comment(board, tid, cid, pattern="(", actor="mb")
    with pytest.raises(ValueError, match="is not on task"):
        kb.redact_comment(board, tid, other_cid, pattern="ruben-[0-9]+", actor="mb")
    assert _body(board, other_cid) == "ruben-999 on the other card"
    assert _body(board, cid) == "call [redacted] about ruben's bike"


def test_redacted_secret_leaves_db_and_wal_files(board):
    tid = kb.create_task(board, title="t")
    cid = _raw_comment(board, tid, f"key: {TOKEN}")
    kb.redact_comment(board, tid, cid, actor="mb")
    db = kb.kanban_db_path()
    for path in (db, db.with_name(db.name + "-wal")):
        if path.exists():
            assert TOKEN.encode() not in path.read_bytes(), path


def _cli(*argv: str) -> int:
    parser = argparse.ArgumentParser(prog="hermes", add_help=False)
    kc.build_parser(parser.add_subparsers(dest="command"))
    return kc.kanban_command(parser.parse_args(["kanban", *argv]))


def test_cli_comment_redact_then_nothing_to_redact(board, capsys):
    tid = kb.create_task(board, title="t")
    cid = _raw_comment(board, tid, f"key: {TOKEN}")
    assert _cli("comment-redact", tid, str(cid)) == 0
    assert "Redacted" in capsys.readouterr().out
    assert _cli("comment-redact", tid, str(cid)) == 0
    assert "nothing to redact" in capsys.readouterr().out
    assert _cli("comment-redact", tid, str(cid + 99)) == 1


def test_cli_comment_redact_refused_for_fenced_delegated_child(board, monkeypatch, capsys):
    tid = kb.create_task(board, title="t")
    cid = _raw_comment(board, tid, f"key: {TOKEN}")
    monkeypatch.setenv("HERMES_DELEGATED_CHILD_CONTEXT", str(kb.kanban_home()))
    assert _cli("comment-redact", tid, str(cid)) == 1
    assert "delegate_task" in capsys.readouterr().err
    assert TOKEN in _body(board, cid)
