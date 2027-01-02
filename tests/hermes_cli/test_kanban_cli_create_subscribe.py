"""`hermes kanban create` subscribes the chat that ran it (upstream PR #116482).

A finished card wakes that one chat. A worker or a scheduled job subscribes
nobody, even when a stale session env leaked into the process.
"""

from __future__ import annotations

import json
from pathlib import Path

from hermes_cli import kanban as kc
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_notify as kbn


def _home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _clear_origin(monkeypatch):
    for name in (
        "HERMES_KANBAN_TASK", "HERMES_CRON_SCRIPT", "HERMES_CRON_SESSION",
        "HERMES_SESSION_PLATFORM", "HERMES_SESSION_CHAT_ID", "HERMES_SESSION_THREAD_ID",
        "HERMES_SESSION_KEY", "HERMES_SESSION_ID", "HERMES_SESSION_USER_ID",
        "HERMES_SESSION_USER_ID_ALT", "HERMES_SESSION_CHAT_TYPE",
    ):
        monkeypatch.delenv(name, raising=False)


def _run(capsys, title="from the chat"):
    import argparse
    root = argparse.ArgumentParser(prog="hermes")
    kc.build_parser(root.add_subparsers())
    args = root.parse_args(["kanban", "create", title, "--assignee", "default", "--json"])
    assert kc._cmd_create(args) == 0
    return json.loads(capsys.readouterr().out)


def _subs(task_id):
    with kbc.connect_closing() as conn:
        return kbn.list_notify_subs(conn, task_id)


def test_chat_create_subscribes_that_chat_once(tmp_path, monkeypatch, capsys):
    _home(tmp_path, monkeypatch)
    _clear_origin(monkeypatch)
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "telegram")
    monkeypatch.setenv("HERMES_SESSION_CHAT_ID", "chat-42")
    monkeypatch.setenv("HERMES_SESSION_THREAD_ID", "thread-7")

    payload = _run(capsys)
    assert payload["subscribed"] is True
    rows = _subs(payload["id"])
    assert len(rows) == 1
    assert rows[0]["platform"] == "telegram"
    assert rows[0]["chat_id"] == "chat-42"
    assert rows[0]["thread_id"] == "thread-7"
    # One row, notify+wake: the notifier wakes this chat once when the card finishes.
    assert rows[0]["delivery_mode"] == "notify+wake"

    again = _run(capsys, title="second card")
    assert len(_subs(again["id"])) == 1
    assert len(_subs(payload["id"])) == 1


def test_cli_without_a_chat_subscribes_nobody(tmp_path, monkeypatch, capsys):
    _home(tmp_path, monkeypatch)
    _clear_origin(monkeypatch)
    monkeypatch.setenv("HERMES_SESSION_ID", "cli-run-not-a-channel")

    payload = _run(capsys, title="bare cli")
    assert payload["subscribed"] is False
    assert _subs(payload["id"]) == []


def test_worker_create_subscribes_nobody_even_with_a_leaked_chat(tmp_path, monkeypatch, capsys):
    _home(tmp_path, monkeypatch)
    _clear_origin(monkeypatch)
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_parent")
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "telegram")
    monkeypatch.setenv("HERMES_SESSION_CHAT_ID", "chat-42")

    payload = _run(capsys, title="worker card")
    assert payload["subscribed"] is False
    assert _subs(payload["id"]) == []


def test_scheduled_job_subscribes_nobody_even_with_a_leaked_chat(tmp_path, monkeypatch, capsys):
    _home(tmp_path, monkeypatch)
    _clear_origin(monkeypatch)
    monkeypatch.setenv("HERMES_CRON_SCRIPT", "1")
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "telegram")
    monkeypatch.setenv("HERMES_SESSION_CHAT_ID", "chat-42")

    payload = _run(capsys, title="cron card")
    assert payload["subscribed"] is False
    assert _subs(payload["id"]) == []
    # The tool path shares the same gate: a leaked chat still does not subscribe.
    with kbc.connect_closing() as conn:
        assert kbn.auto_subscribe_session(conn, payload["id"]) is False
    assert _subs(payload["id"]) == []


def test_setting_off_subscribes_nobody(tmp_path, monkeypatch, capsys):
    home = _home(tmp_path, monkeypatch)
    (home / "config.yaml").write_text("kanban:\n  auto_subscribe_on_create: false\n", encoding="utf-8")
    _clear_origin(monkeypatch)
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "telegram")
    monkeypatch.setenv("HERMES_SESSION_CHAT_ID", "chat-42")

    payload = _run(capsys, title="gated")
    assert payload["subscribed"] is False
    assert _subs(payload["id"]) == []
