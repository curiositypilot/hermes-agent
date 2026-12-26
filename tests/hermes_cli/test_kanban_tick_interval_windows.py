"""The crash-storm brake and the stuck warning are timed in seconds, not dispatcher ticks.

Regression for intake t_70f411cb: both assumed 60 s ticks, so ``kanban.dispatch_interval_seconds: 15``
would have let most crash storms through and warned about a stuck board after 75 s.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway import kanban_watchers as kw
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd

# Recorded crashes, anonymized: ``[offset_s, card number, fingerprint number]``.
CRASH_STREAM = Path(__file__).parent / "fixtures" / "kanban_crash_stream.json"
START = 1_800_000_000


class _Clock:
    def __init__(self) -> None:
        self.now = float(START)

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch):
    c = _Clock()
    monkeypatch.setattr(time, "time", c)
    return c


@pytest.fixture
def conn(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(kb, "_pid_alive", lambda pid: False)
    kb.init_db()
    c = kbc.connect()
    yield c
    c.close()


# --- crash-storm brake ----------------------------------------------------------------


def _card(conn) -> str:
    return kb.create_task(conn, title="c", assignee="w")


def _crash(conn, card: str, pid: int, exit_code: int = 1) -> None:
    """Run ``card``, let its worker die with ``exit_code``, and sweep once (one tick)."""
    host = kb._claimer_id().split(":", 1)[0]
    assert kb.claim_task(conn, card, claimer=f"{host}:mock") is not None
    kbd._set_worker_pid(conn, card, pid)
    kbd._record_worker_exit(pid, exit_code << 8)
    assert kbd.detect_crashed_workers(conn) == [card]


def _storm_blocked(conn, card: str) -> bool:
    rows = conn.execute("SELECT payload FROM task_events WHERE task_id = ? AND kind = 'gave_up'", (card,))
    return kb.get_task(conn, card).status == "blocked" and any(json.loads(r[0]).get("sticky") for r in rows)


@pytest.mark.platforms("linux")
def test_three_crashes_across_ticks_trip(conn, clock):
    cards = [_card(conn) for _ in range(3)]
    for i, card in enumerate(cards):
        _crash(conn, card, 991000 + i)
        clock.now += 15

    assert _storm_blocked(conn, cards[2])
    # Earlier cards keep their one retry; only the crash that completes the storm is held.
    assert [kb.get_task(conn, c).status for c in cards[:2]] == ["ready", "ready"]


@pytest.mark.platforms("linux")
def test_crashes_outside_window_do_not_trip(conn, clock):
    cards = [_card(conn) for _ in range(3)]
    for i, (card, wait) in enumerate(zip(cards, (46, 15, 0))):
        _crash(conn, card, 991000 + i)
        clock.now += wait

    assert [kb.get_task(conn, c).status for c in cards] == ["ready"] * 3


@pytest.mark.platforms("linux")
def test_same_card_twice_counts_once(conn, clock):
    twice, other = _card(conn), _card(conn)
    for i, card in enumerate((twice, twice, other)):
        _crash(conn, card, 991000 + i)
        clock.now += 15

    assert kb.get_task(conn, other).status == "ready"
    assert not _storm_blocked(conn, twice)


@pytest.mark.platforms("linux")
def test_different_fingerprints_do_not_trip(conn, clock):
    cards = [_card(conn) for _ in range(3)]
    for i, card in enumerate(cards):
        _crash(conn, card, 991000 + i, exit_code=i + 1)
        clock.now += 15

    assert [kb.get_task(conn, c).status for c in cards] == ["ready"] * 3


def _replay(conn, interval: int, window: int) -> int:
    """Systemic crashes when the recorded stream is swept every ``interval`` seconds."""
    ticks: dict[int, list[tuple[str, str]]] = {}
    for offset, card, fp in json.loads(CRASH_STREAM.read_text()):
        tick = START + (offset // interval + 1) * interval
        ticks.setdefault(tick, []).append((f"t_{card}", f"error kind {fp}"))
    conn.execute("DELETE FROM task_runs")
    systemic = 0
    for now, crashes in sorted(ticks.items()):
        conn.executemany(
            "INSERT INTO task_runs (task_id, status, outcome, started_at, ended_at, error) "
            "VALUES (?, 'crashed', 'crashed', ?, ?, ?)",
            [(card, now - 1, now, error) for card, error in crashes],
        )
        details = [(card, 1, "h:1", SimpleNamespace(error_text=error)) for card, error in crashes]
        tripped = kbd.systemic_fingerprints(conn, details, now - window)
        systemic += sum(kbd._error_fingerprint(error) in tripped for _, error in crashes)
    return systemic


def test_recorded_crash_replay(conn):
    window = kbd._SYSTEMIC_CRASH_WINDOW_SECONDS
    assert _replay(conn, 60, window) == 123
    assert _replay(conn, 15, window) == 123
    # Window 0 leaves only the current tick's crashes: the count before the fix.
    assert _replay(conn, 15, 0) == 38


# --- stuck warning --------------------------------------------------------------------


def _stuck_warnings(monkeypatch, clock, interval: int, ticks: int, *, spawn_at=None, hold_at=None):
    """Drive the watcher with a card nobody spawns; ``[(tick, bad ticks reported), ...]``."""
    tick = 0
    warnings: list[tuple[int, int]] = []
    watcher = kw.GatewayKanbanWatchersMixin()
    watcher._running = True

    def allowed():
        nonlocal tick
        tick += 1
        watcher._running = tick < ticks
        return tick != hold_at

    class _Dispatcher:
        def __init__(self, *_args):
            pass

        def tick_once(self):
            spawned = [("t_x", "w", "/tmp")] if tick == spawn_at else []
            return [("b", kbd.DispatchResult(spawned=spawned))]

        def ready_nonempty(self, _held):
            return True

    async def sleep(seconds):
        clock.now += seconds

    async def inline(fn, *args):
        return fn(*args)

    def warning(msg, *args):
        if msg.startswith("kanban dispatcher stuck"):
            warnings.append((tick, args[0]))

    config = {"dispatch_interval_seconds": interval, "auto_decompose": False}
    monkeypatch.setattr(watcher, "_kanban_dispatcher_boot", lambda: (lambda: {"kanban": config}, kb, config),
                        raising=False)
    monkeypatch.setattr(kw, "_kanban_dispatch_allowed", allowed)
    monkeypatch.setattr(kw, "_KanbanDispatcher", _Dispatcher)
    monkeypatch.setattr(kw, "_to_thread_process_service", inline)
    monkeypatch.setattr(kw.asyncio, "sleep", sleep)
    monkeypatch.setattr(kw.logger, "warning", warning)
    monkeypatch.setattr(kbd, "reap_worker_zombies", list)
    asyncio.run(watcher._kanban_dispatcher_watcher())
    assert tick == ticks
    return warnings


def test_stuck_warning_waits_300s_at_15s_interval(monkeypatch, clock):
    # Tick 1 starts the streak, so tick 21 is 300 s later; the next warning is 300 s after that.
    assert _stuck_warnings(monkeypatch, clock, 15, 41) == [(21, 21), (41, 41)]


@pytest.mark.parametrize("reset", ["spawn_at", "hold_at"])
def test_stuck_streak_restarts_after_a_reset(monkeypatch, clock, reset):
    # Tick 10 ends the first streak; the second starts at tick 11.
    assert _stuck_warnings(monkeypatch, clock, 15, 31, **{reset: 10}) == [(31, 21)]


def test_stuck_warning_unchanged_at_60s_interval(monkeypatch, clock):
    assert _stuck_warnings(monkeypatch, clock, 60, 6) == [(6, 6)]
