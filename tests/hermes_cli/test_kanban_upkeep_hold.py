"""Upkeep hold: new priority 0-1 cards wait while priority 2+ work is queued (intake t_1559d4b3)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_db_dispatch_holds as holds
from hermes_cli import kanban_diagnostics as kd
from hermes_cli import kanban_routing as kr

_LOAD = kr.load_routing_config  # real parser, immune to monkeypatching
HOUR = 3600


@pytest.fixture
def conn(tmp_path, monkeypatch, all_assignees_spawnable):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(kr, "pool_availability", lambda provider, model, *, now=None: kr.Availability(True, "pool ok"))
    kb.init_db()
    c = kbc.connect()
    yield c
    c.close()


def _routing(**upkeep) -> dict:
    lane = [{"model": "m", "provider": "p"}]
    return {"routing": {"enabled": True, "tiers": {t: lane for t in kr.TIER_ORDER}, "review": lane,
                        "upkeep_hold": upkeep}}


@pytest.fixture
def hold_on(monkeypatch):
    cfg = _LOAD(_routing(enabled=True))
    monkeypatch.setattr(kr, "load_routing_config", lambda kanban_cfg=None: cfg)


_REACH = {
    "running": lambda conn, tid: kb.claim_task(conn, tid),
    "blocked": lambda conn, tid: kb.block_task(conn, tid, reason="needs MB", kind="needs_input"),
    "scheduled": lambda conn, tid: kb.schedule_task(conn, tid, reason="later", until="2099-01-01"),
    "review": lambda conn, tid: kb.request_review(conn, tid, summary="done"),
    "done": lambda conn, tid: kb.complete_task(conn, tid, summary="done"),
}


def _card(conn, priority, *, status=None, **kw):
    """A card; ``status`` is reached through the board's real transition."""
    kw.setdefault("assignee", "w")
    tid = kb.create_task(conn, title=f"p{priority}", priority=priority, complexity="S", **kw)
    if status is not None:
        assert _REACH[status](conn, tid)
        assert kb.get_task(conn, tid).status == status
    return tid


def _queue_priority_work(conn):
    """A priority 2 card in ``todo`` behind a running one: queued, and nothing for this tick to spawn."""
    return _card(conn, 2, parents=[_card(conn, 2, status="running")])


def _tick(conn, **kw):
    started: list[str] = []

    def spawn(task, workspace, board=None):
        started.append(task.id)
        return 4242

    res = kbd.dispatch_once(conn, spawn_fn=spawn, max_spawn=20, max_in_progress=20, **kw)
    return started, res


def _hold_rows(conn, tid):
    return [e for e in kb.list_events(conn, tid) if e.kind == "routing_held"]


def _at(monkeypatch, when):
    """Move the routing clock only: claims and runs keep real time."""
    monkeypatch.setattr(kr, "time", SimpleNamespace(time=lambda: when))


def test_off_by_default(conn, monkeypatch):
    cfg = _LOAD({"routing": {k: v for k, v in _routing()["routing"].items() if k != "upkeep_hold"}})
    monkeypatch.setattr(kr, "load_routing_config", lambda kanban_cfg=None: cfg)
    _queue_priority_work(conn)
    low = _card(conn, 1)
    assert _tick(conn)[0] == [low]


def test_new_low_priority_cards_wait_and_priority_work_starts(conn, hold_on):
    _queue_priority_work(conn)
    low, lowest, mine = _card(conn, 1), _card(conn, 0), _card(conn, 2)
    started, res = _tick(conn)
    assert started == [mine]
    assert {row[0] for row in res.upkeep_held} == {low, lowest} == holds.quota_held_ids([res])
    assert res.quota_held == []
    assert kb.get_task(conn, low).status == "ready" and kb.get_task(conn, low).consecutive_failures == 0


@pytest.mark.parametrize("status", [None, "blocked", "scheduled", "running", "unassigned"])
def test_priority_work_that_is_not_queued_holds_nothing(conn, hold_on, status):
    if status == "unassigned":
        _card(conn, 2, assignee=None)
    elif status is not None:
        _card(conn, 2, status=status)
    low = _card(conn, 1)
    assert _tick(conn)[0] == [low]


@pytest.mark.parametrize("ancestor", ["blocked", "scheduled"])
@pytest.mark.parametrize("depth", [1, 2])
def test_priority_work_behind_a_parked_ancestor_holds_nothing(conn, hold_on, ancestor, depth):
    parent = _card(conn, 2, status=ancestor)
    for _ in range(depth):
        parent = _card(conn, 2, parents=[parent])
    low = _card(conn, 1)
    assert _tick(conn)[0] == [low]


def test_priority_work_whose_open_ancestors_are_all_todo_holds_nothing(conn, hold_on, monkeypatch):
    waiting = _card(conn, 2, parents=[_card(conn, 1)])
    # Promotion would release the ancestor at once; a card it cannot promote stays ``todo``.
    monkeypatch.setattr(kb, "recompute_ready", lambda *a, **k: 0)
    conn.execute("UPDATE tasks SET status = 'todo'")
    conn.commit()
    low = _card(conn, 1)
    assert kb.get_task(conn, waiting).status == "todo"
    assert _tick(conn)[0] == [low]


def test_low_priority_cards_that_are_never_held(conn, hold_on):
    _queue_priority_work(conn)
    needed = _card(conn, 1)
    _card(conn, 2, parents=[needed])
    returned = _card(conn, 1)
    conn.execute("UPDATE tasks SET started_at = ? WHERE id = ?", (int(time.time()) - HOUR, returned))
    begun = _card(conn, 1, status="running")
    kb.complete_task(conn, begun, summary="done", force=True)
    later_stage = _card(conn, 1, parents=[begun])
    his = _card(conn, 1, created_by="user")
    review = _card(conn, 1, status="review")
    started, res = _tick(conn)
    assert set(started) == {needed, returned, later_stage, his, review}
    assert res.upkeep_held == []


def test_first_stage_and_finished_dependants_do_not_exempt(conn, hold_on):
    _queue_priority_work(conn)
    intake_root = _card(conn, 1, status="done")  # completed by its filer, never started
    first_stage = _card(conn, 1, parents=[intake_root])
    was_needed = _card(conn, 1)
    dependant = _card(conn, 2, parents=[was_needed])
    conn.execute("UPDATE tasks SET status = 'done' WHERE id = ?", (dependant,))
    conn.commit()
    started, res = _tick(conn)
    assert started == []
    assert {row[0] for row in res.upkeep_held} == {first_stage, was_needed}


def test_one_hold_row_with_a_fixed_valve_that_then_releases_the_card(conn, hold_on, monkeypatch):
    _queue_priority_work(conn)
    low = _card(conn, 1)
    t0 = int(time.time())
    for hours in (0, 1, 20):
        _at(monkeypatch, t0 + hours * HOUR)
        assert _tick(conn)[0] == []
    _queue_priority_work(conn)  # a different set of queued cards is still the same hold
    _at(monkeypatch, t0 + 48 * HOUR - 1)
    assert _tick(conn)[0] == []
    rows = _hold_rows(conn, low)
    assert len(rows) == 1
    assert rows[0].payload["reason"] == "upkeep_hold" and rows[0].payload["retry_at"] == t0 + 48 * HOUR

    _at(monkeypatch, t0 + 48 * HOUR)
    assert _tick(conn)[0] == [low]


def test_stranded_alarm_is_quiet_until_the_valve_is_overdue(conn, hold_on):
    _queue_priority_work(conn)
    low = _card(conn, 1)
    _tick(conn)
    valve = _hold_rows(conn, low)[0].payload["retry_at"]

    def stranded(now):
        diags = kd.compute_task_diagnostics(kb.get_task(conn, low), kb.list_events(conn, low), [], now=now)
        return [d for d in diags if d.kind == "stranded_in_ready"]

    assert stranded(valve - 1) == []
    assert stranded(valve + HOUR)


def test_database_error_in_the_queued_query_holds_nothing(conn, hold_on, monkeypatch):
    _queue_priority_work(conn)
    low = _card(conn, 1)
    monkeypatch.setattr(kr, "_QUEUED_PRIORITY_SQL", "SELECT id FROM no_such_table")
    assert _tick(conn)[0] == [low]


@pytest.mark.parametrize("raw", [
    None, "junk", {"max_wait_hours": 0}, {"max_wait_hours": -1}, {"max_wait_hours": True}, {"max_wait_hours": "x"},
    {"max_wait_hours": float("nan")}, {"exempt_creators": "user"}, {"exempt_creators": [1]}, {"enabled": "yes"},
])
def test_malformed_config_keeps_the_defaults(raw):
    assert _LOAD({"routing": {"enabled": True, "upkeep_hold": raw}}).upkeep_hold == kr.UpkeepHoldConfig()


def test_config_values_are_read():
    cfg = _LOAD(_routing(enabled=True, max_wait_hours=1.5, exempt_creators=["me"])).upkeep_hold
    assert cfg == kr.UpkeepHoldConfig(True, 1.5, frozenset({"me"}))


def test_cli_names_the_hold(conn, monkeypatch, capsys):
    from hermes_cli import kanban as kcli
    from hermes_cli.config import load_config, save_config
    from hermes_cli.kanban_parser import build_parser

    config = load_config()  # through the real loader: the switch in config.yaml reaches the dispatcher
    config["kanban"].update(_routing(enabled=True))
    save_config(config)
    queued = _queue_priority_work(conn)
    low = _card(conn, 1)
    parser = argparse.ArgumentParser()
    build_parser(parser.add_subparsers(dest="cmd"))

    def run(*argv):
        assert kcli.kanban_command(parser.parse_args(["kanban", *argv])) == 0
        return capsys.readouterr().out

    out = run("dispatch", "--dry-run")
    assert f"Held (upkeep_hold): {low} — {kr.UPKEEP_NOTE}, retry ~" in out
    assert f"Guarded (upkeep_hold): {low}" not in out
    held = json.loads(run("dispatch", "--dry-run", "--json"))["upkeep_held"]
    assert [row["task_id"] for row in held] == [low] and held[0]["retry_at"] > time.time()
    route = run("route", low)
    assert "upkeep held" in route and "retry ~" in route and f"queued: {queued}" in route
