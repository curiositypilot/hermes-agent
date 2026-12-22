"""A provider refusing every card pauses dispatch to it and resumes by itself (intake t_96ce99d9)."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_provider_outage as kpo
from hermes_cli import kanban_routing as kr

FIXTURE = Path(__file__).parent / "fixtures" / "kanban_outage_2026_12_21.json"
NOW = 1_800_000_000
REFUSAL = "HTTP 403: OAuth authentication is currently not allowed for this organization."
_LOAD = kr.load_routing_config  # the real parser, immune to the patch below


@pytest.fixture
def conn(tmp_path, monkeypatch, all_assignees_spawnable):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(kr, "pool_availability", lambda *a, **k: kr.Availability(True, "pool ok"))
    cfg = _LOAD({"routing": {
        "enabled": True, "escalate": False,
        "tiers": {"S": [{"model": "m-a", "provider": "prov-a"}], "M": [{"model": "m-b", "provider": "prov-b"}]},
        "review": [{"model": "m-r", "provider": "prov-a"}],
    }})
    monkeypatch.setattr(kr, "load_routing_config", lambda kanban_cfg=None: cfg)
    kb.init_db()
    c = kbc.connect()
    yield c
    c.close()


def _run(conn, card, end, *, start=None, outcome="crashed", refused=True, provider="prov-a"):
    """One finished run as the dispatcher records it: the run row plus its ``routed`` event."""
    meta = {"terminal_provider": True, "worker_output": f"noise\nProvider said: {REFUSAL}"} if refused else {}
    run_id = conn.execute(
        "INSERT INTO task_runs (task_id, status, outcome, started_at, ended_at, metadata) VALUES (?,?,?,?,?,?)",
        (card, outcome, outcome, end - 60 if start is None else start, end, json.dumps(meta))).lastrowid
    conn.execute("INSERT INTO task_events (task_id, run_id, kind, payload, created_at) VALUES (?,?,'routed',?,?)",
                 (card, run_id, json.dumps({"provider": provider, "model": "m"}), end))
    conn.commit()


def _open_outage(conn, last):
    for i in range(3):
        _run(conn, f"t_seed{i}", last - 2 + i)


def _ctx(conn, now):
    return kr.RoutingContext(conn, kr.load_routing_config(), now=now)


def _dispatch(conn):
    spawned: list[str] = []

    def spawn(task, workspace, board=None):
        spawned.append(task.id)
        return 4242

    return kbd.dispatch_once(conn, spawn_fn=spawn), spawned


# ---- detection -----------------------------------------------------------------------------


def test_replay_of_the_recorded_incident(conn):
    for card, start, end, outcome, exit_kind, provider, _model in json.loads(FIXTURE.read_text())["runs"]:
        _run(conn, card, end, start=start, outcome=outcome,
             refused=exit_kind == "terminal_provider", provider=provider)

    def outage(h, m, s=0):
        at = datetime(2026, 12, 21, h, m, s, tzinfo=UTC).timestamp()
        return kpo.provider_outages(conn, at).get("anthropic")

    assert outage(14, 16, 1) is None  # one refused card while the fallback still worked
    opened = outage(15, 0, 41)
    assert opened is not None and opened.next_probe == opened.last_failure + kpo.PROBE_BASE_SECONDS
    assert outage(19, 48) is not None
    assert outage(20, 30) is None  # closed by the first run that worked


def test_opens_only_on_distinct_cards_in_a_row(conn):
    for i in range(3):
        _run(conn, "t_same", NOW - 100 + i)
    _run(conn, "t_two", NOW - 90)
    assert kpo.provider_outages(conn, NOW) == {}

    _run(conn, "t_ok", NOW - 80, outcome="completed", refused=False)
    _run(conn, "t_three", NOW - 70)
    assert kpo.provider_outages(conn, NOW) == {}  # the success in between reset the count

    _run(conn, "t_four", NOW - 60)
    _run(conn, "t_five", NOW - 50)
    outages = kpo.provider_outages(conn, NOW)
    assert set(outages) == {"prov-a"}
    assert outages["prov-a"].sample_error == REFUSAL
    ctx = _ctx(conn, NOW)
    refused = ctx.availability(kr.TierCandidate("m-a", "prov-a"), None)
    assert not refused.available and refused.until == outages["prov-a"].next_probe
    assert ctx.availability(kr.TierCandidate("m-b", "prov-b"), None).available


@pytest.mark.parametrize("outcome", ["completed", "blocked", "review_requested"])
def test_a_run_the_worker_ended_itself_closes_the_outage(conn, outcome):
    _open_outage(conn, NOW - 100)
    assert kpo.provider_outages(conn, NOW)
    _run(conn, "t_ok", NOW - 10, outcome=outcome, refused=False)
    assert kpo.provider_outages(conn, NOW) == {}


def test_failed_probes_double_the_wait_up_to_the_cap(conn):
    last = NOW
    _open_outage(conn, last)
    # A run already in flight when the outage opened is not a probe.
    _run(conn, "t_late", last + 30, start=last - 60)
    last += 30
    waits = []
    for _ in range(4):
        outage = kpo.provider_outages(conn, last + 1)["prov-a"]
        waits.append(outage.next_probe - outage.last_failure)
        last = outage.next_probe + 60
        _run(conn, "t_seed0", last, start=outage.next_probe)
    assert waits == [900, 1800, 3600, 3600]


# ---- routing -------------------------------------------------------------------------------


def test_every_lane_and_route_kind_is_held(conn, monkeypatch):
    monkeypatch.setattr(kr, "_profile_model", lambda home: kr.TierCandidate("m-p", "prov-a"))
    _open_outage(conn, NOW - 10)
    ctx = _ctx(conn, NOW)
    pinned = kb.create_task(conn, title="p", assignee="w", model_override="m-x", provider_override="prov-a")
    unlabeled = kb.create_task(conn, title="u", assignee="w")
    tiered = kb.create_task(conn, title="s", assignee="w", complexity="S")
    next_probe = kpo.provider_outages(conn, NOW)["prov-a"].next_probe
    for tid, lane in ((pinned, "ready"), (unlabeled, "ready"), (tiered, "ready"), (tiered, "review")):
        route = ctx.decide_for_lane(kb.get_task(conn, tid), lane)
        assert (route.source, route.retry_at) == ("exhausted", next_probe), (tid, lane)
        assert "provider refused sign-in or model (3 cards)" in route.skipped[-1]["reason"]


def test_one_test_card_per_interval(conn, monkeypatch):
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: True)  # the fake workers keep running
    now = int(time.time())
    _open_outage(conn, now - 60)
    cards = [kb.create_task(conn, title=f"c{i}", assignee="w", complexity="S") for i in range(3)]
    other = kb.create_task(conn, title="other", assignee="w", complexity="M")

    result, spawned = _dispatch(conn)
    assert spawned == [other]
    assert {t for t, reason in result.respawn_guarded if reason == "tier_exhausted"} == set(cards)

    conn.execute("UPDATE task_runs SET started_at = started_at - 900, ended_at = ended_at - 900 "
                 "WHERE outcome = 'crashed'")
    conn.commit()
    _, spawned = _dispatch(conn)
    assert len(spawned) == 1 and spawned[0] in cards
    assert _dispatch(conn)[1] == []  # the test card is still running


# ---- accounting ----------------------------------------------------------------------------


def _crash(conn, monkeypatch, tids):
    """Run ``tids`` through the real claim -> exit 78 -> crash sweep."""
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    host = kb._claimer_id().split(":", 1)[0]
    for tid in tids:
        task = kb.claim_task(conn, tid, claimer=f"{host}:w")
        pid = 71000 + task.current_run_id
        kb._append_event(conn, tid, "routed", {"provider": "prov-a", "model": "m-a"}, run_id=task.current_run_id)
        conn.execute("UPDATE tasks SET worker_pid = ? WHERE id = ?", (pid, tid))
        conn.commit()
        kbd._record_worker_exit(pid, kb.KANBAN_TERMINAL_PROVIDER_EXIT_CODE << 8)
    kbd.detect_crashed_workers(conn)


def test_outage_charges_no_card_and_releases_the_ones_it_blocked(conn, monkeypatch):
    first, second, third, by_hand = (
        kb.create_task(conn, title=t, assignee="w", complexity="S") for t in ("1", "2", "3", "4"))
    kb.block_task(conn, by_hand, reason="needs a decision", kind="needs_input")

    _crash(conn, monkeypatch, [first])
    _crash(conn, monkeypatch, [second])
    assert [kb.get_task(conn, t).status for t in (first, second)] == ["blocked", "blocked"]  # below 3: as before

    _crash(conn, monkeypatch, [third])
    for tid in (first, second, third):
        task = kb.get_task(conn, tid)
        assert (task.status, task.consecutive_failures) == ("ready", 0), tid
    assert kb.get_task(conn, by_hand).status == "blocked"
    assert "unblocked" in [e.kind for e in kb.list_events(conn, first)]

    conn.execute("UPDATE tasks SET consecutive_failures = 1 WHERE id = ?", (third,))
    conn.commit()
    _crash(conn, monkeypatch, [third])  # a failed test card
    assert kb.get_task(conn, third).consecutive_failures == 1
    assert "gave_up" not in [e.kind for e in kb.list_events(conn, third)]


def test_a_card_blocked_again_by_a_person_stays_blocked(conn, monkeypatch):
    first, second, third = (kb.create_task(conn, title=t, assignee="w", complexity="S") for t in "123")
    _crash(conn, monkeypatch, [first])
    kb.unblock_task(conn, first)
    kb.block_task(conn, first, reason="hold this one", kind="needs_input")
    _crash(conn, monkeypatch, [second])
    _crash(conn, monkeypatch, [third])
    assert kb.get_task(conn, first).status == "blocked"
    assert kb.get_task(conn, second).status == "ready"
