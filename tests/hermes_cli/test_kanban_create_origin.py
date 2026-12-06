"""`hermes kanban create` run from a gateway chat turn records the chat as the card's origin.

The terminal (and execute_code's terminal) child inherits the turn's ``HERMES_SESSION_*``; the
CLI create path then stamps ``session_id`` and writes one ``origin`` notify subscription. Cron,
dispatched workers and plain CLI runs write nothing; a worker's children of an origin card
inherit ``origin_fail``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from hermes_cli import kanban as kc
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_notify as kbn

SESSION_ID = "20261203_134645_97ab2594"
GATEWAY_ENV = {
    "HERMES_SESSION_PLATFORM": "telegram",
    "HERMES_SESSION_CHAT_ID": "-1003882011045",
    "HERMES_SESSION_CHAT_TYPE": "group",
    "HERMES_SESSION_THREAD_ID": "666",
    "HERMES_SESSION_KEY": "agent:main:telegram:group:-1003882011045:666",
    "HERMES_SESSION_ID": SESSION_ID,
    "HERMES_SESSION_MESSAGE_ID": "4242",
}


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for name in (*GATEWAY_ENV, "HERMES_KANBAN_TASK", "HERMES_CRON_SESSION"):
        monkeypatch.delenv(name, raising=False)
    kb.init_db()
    from hermes_state import SessionDB
    state = SessionDB(db_path=home / "state.db")
    state.create_session(SESSION_ID, source="telegram")
    state.close()
    return home


def _create(*argv: str) -> str:
    """Drive the real ``hermes kanban create`` parser into ``_cmd_create``; returns the new id."""
    root = argparse.ArgumentParser(prog="hermes")
    kc.build_parser(root.add_subparsers())
    assert kc._cmd_create(root.parse_args(["kanban", "create", *argv])) == 0
    with kbc.connect_closing() as conn:
        return kb.list_tasks(conn)[-1].id


def _state(tid):
    with kbc.connect_closing() as conn:
        task = kb.get_task(conn, tid)
        assert task is not None
        return task, kbn.list_notify_subs(conn, tid)


def test_create_in_gateway_chat_turn_records_origin(kanban_home, monkeypatch, capsys):
    for name, value in GATEWAY_ENV.items():
        monkeypatch.setenv(name, value)
    tid = _create("Embed observe on cosum", "--assignee", "worker")
    qa = _create("QA: embed observe", "--assignee", "worker", "--parent", tid)
    capsys.readouterr()

    task, subs = _state(tid)
    assert task.session_id == SESSION_ID
    assert len(subs) == 1
    sub = subs[0]
    assert (sub["platform"], sub["chat_id"], sub["thread_id"]) == ("telegram", "-1003882011045", "666")
    assert sub["delivery_mode"] == "origin"
    assert sub["delivery_metadata"]["origin_batch"] == "4242", "the origin message is the batch"
    # A card the chat itself creates under another chat card is a batch member, not a child.
    _, qa_subs = _state(qa)
    assert [(s["delivery_mode"], s["delivery_metadata"]["origin_batch"]) for s in qa_subs] == [("origin", "4242")]


def test_batch_falls_back_to_session_key_and_ten_minute_bucket(kanban_home, monkeypatch, capsys):
    for name, value in GATEWAY_ENV.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("HERMES_SESSION_MESSAGE_ID")
    tid = _create("No message id", "--assignee", "worker")
    capsys.readouterr()
    batch = _state(tid)[1][0]["delivery_metadata"]["origin_batch"]
    key, _, bucket = batch.rpartition(":")
    assert key == GATEWAY_ENV["HERMES_SESSION_KEY"]
    assert bucket.endswith("0Z"), "creation time floored to a 10-minute UTC bucket"


@pytest.mark.parametrize("extra_env", [
    {},  # plain CLI: no gateway chat
    {"HERMES_KANBAN_TASK": "t_parent"},  # dispatched worker that inherited chat vars
    {"HERMES_CRON_SESSION": "1"},  # cron run
], ids=["plain-cli", "worker", "cron"])
def test_create_outside_a_chat_turn_writes_no_origin(kanban_home, monkeypatch, capsys, extra_env):
    if extra_env:
        for name, value in GATEWAY_ENV.items():
            monkeypatch.setenv(name, value)
    for name, value in extra_env.items():
        monkeypatch.setenv(name, value)
    tid = _create("Not from chat", "--assignee", "worker")
    capsys.readouterr()
    task, subs = _state(tid)
    assert subs == []
    assert task.session_id is None


def test_worker_child_of_origin_card_inherits_origin_fail(kanban_home, monkeypatch, capsys):
    for name, value in GATEWAY_ENV.items():
        monkeypatch.setenv(name, value)
    parent = _create("Origin card", "--assignee", "worker")
    # Its worker files a follow-up: inside the dispatched worker tree, not the chat turn.
    monkeypatch.setenv("HERMES_KANBAN_TASK", parent)
    child = _create("Follow-up", "--assignee", "worker", "--parent", parent)
    capsys.readouterr()
    subs = _state(child)[1]
    assert [s["delivery_mode"] for s in subs] == ["origin_fail"]
    assert subs[0]["chat_id"] == "-1003882011045"
