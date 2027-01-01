"""A Kanban run's scopes: the configured memory cap, and their stop once the run has ended."""
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_run_scopes as rs

MiB = 1024 * 1024


@pytest.fixture
def home(tmp_path, monkeypatch):
    root = tmp_path / ".hermes"
    (root / "profiles" / "coder").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    return root


def _cap(directory, value):
    (directory / "config.yaml").write_text(f"kanban:\n  worker_memory_max_mb: {value}\n", encoding="utf-8")


@pytest.mark.parametrize("value, expected", [
    ("8192", 8192 * MiB), ("null", None), ('"lots"', None), ("0", None), ("-5", None), ("true", None)])
def test_cap_comes_from_config_and_a_bad_value_is_ignored(home, value, expected):
    _cap(home, value)
    assert rs.configured_worker_memory_max_bytes() == expected


def test_profile_gateway_uses_the_board_cap_unless_it_sets_its_own(home, monkeypatch):
    """The board's cap sits in the root config; a card's turn runs under its assignee's profile."""
    profile = home / "profiles" / "coder"
    (profile / "config.yaml").write_text("{}\n", encoding="utf-8")
    _cap(home, 8192)
    monkeypatch.setenv("HERMES_HOME", str(profile))
    assert rs.configured_worker_memory_max_bytes() == 8192 * MiB
    _cap(profile, 2048)
    assert rs.configured_worker_memory_max_bytes() == 2048 * MiB


def test_unreadable_config_leaves_the_default_bound(home, monkeypatch):
    """``ConfigBackendUnavailable`` is a SystemExit: it must not escape the spawn thread."""
    from hermes_cli.config_backend import ConfigBackendUnavailable

    def unavailable():
        raise ConfigBackendUnavailable("config.yaml unreadable")

    monkeypatch.setattr("hermes_cli.config.load_config_readonly", unavailable)
    monkeypatch.setattr("hermes_cli.config_effective.load_root_config", unavailable)
    assert rs.configured_worker_memory_max_bytes() is None


def _run(conn, *, ended_ago=None):
    task_id = kb.create_task(conn, title="card", assignee="coder")
    kb.claim_task(conn, task_id, claimer=kb._claimer_id())
    run_id = kb._current_run_id(conn, task_id)
    if ended_ago is not None:
        assert kb.complete_task(conn, task_id, result="done", expected_run_id=run_id)
        with kb.write_txn(conn):
            conn.execute("UPDATE task_runs SET ended_at = ended_at - ? WHERE id = ?", (ended_ago, run_id))
    return task_id, run_id


def test_reaper_stops_both_scopes_of_an_ended_run_and_nothing_else(home, tmp_path, monkeypatch):
    with kbc.connect_closing(db_path=tmp_path / "board.db") as conn:
        old_task, old_run = _run(conn, ended_ago=600)
        fresh_task, fresh_run = _run(conn, ended_ago=0)
        live_task, live_run = _run(conn)
        base = f"hermes-worker-kanban-{old_task}-run-{old_run}"
        ended = [f"{base}.scope", f"{base}-turn.scope"]
        units = [
            *ended,
            f"hermes-worker-kanban-{fresh_task}-run-{fresh_run}-turn.scope",  # may still be finalising
            f"hermes-worker-kanban-{live_task}-run-{live_run}-turn.scope",
            f"hermes-worker-kanban-t_deadbeef-run-{old_run}.scope",  # another board's run
            f"hermes-worker-kanban-{live_task}-run-{old_run}.scope",
            f"{base}-turnx.scope",
        ]
        stopped = []
        monkeypatch.setattr(rs, "list_systemd_user_scope_units", lambda pattern: units)
        monkeypatch.setattr(rs, "_stop_systemd_unit", lambda unit: stopped.append(unit) or True)
        assert rs.reap_ended_run_scopes(conn) == ended == stopped
        events = conn.execute("SELECT run_id FROM task_events WHERE kind = 'run_scope_reaped'").fetchall()
        assert [row["run_id"] for row in events] == [old_run, old_run]
