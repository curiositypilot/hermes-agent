"""Tests for hermes_cli.kanban_diagnostics — rule-engine that produces
structured distress signals (diagnostics) for kanban tasks.

These tests exercise each rule in isolation using minimal in-memory
task/event/run fixtures (no DB) plus a few integration-style cases
that round-trip through the real kanban_db to make sure the rule
engine works on sqlite3.Row objects as well as dataclasses.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_diagnostics as kd


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _task(**overrides):
    base = {
        "id": "t_demo00",
        "title": "demo task",
        "assignee": "demo",
        "status": "ready",
        "consecutive_failures": 0,
        "last_failure_error": None,
    }
    base.update(overrides)
    return base


def _event(kind, ts=None, **payload):
    return {
        "kind": kind,
        "created_at": int(ts if ts is not None else time.time()),
        "payload": payload or None,
    }


def _run(outcome="completed", run_id=1, error=None):
    return {
        "id": run_id,
        "outcome": outcome,
        "error": error,
    }


# ---------------------------------------------------------------------------
# Each rule — positive + negative + clearing
# ---------------------------------------------------------------------------
















def test_running_with_open_parents_fires_only_while_running():
    """A running card whose parent is not terminal is flagged; the same graph
    on a ready/todo card (the gate is holding it) and a done parent are not."""
    graph = {"parents": [{"id": "t_parent", "title": "p", "status": "todo"}], "children": []}
    diags = kd.compute_task_diagnostics(_task(status="running", started_at=100), [], [], graph=graph)
    assert [d.kind for d in diags] == ["running_with_open_parents"]
    assert diags[0].data["open_parents"] == [{"id": "t_parent", "status": "todo"}]
    assert "hermes kanban unlink t_parent t_demo00" in diags[0].actions[0].payload["command"]
    assert kd.compute_task_diagnostics(_task(status="todo"), [], [], graph=graph) == []
    done_graph = {"parents": [{"id": "t_parent", "title": "p", "status": "done"}], "children": []}
    assert kd.compute_task_diagnostics(_task(status="running"), [], [], graph=done_graph) == []


def test_stuck_in_blocked_fires_past_threshold():
    now = int(time.time())
    task = _task(status="blocked")
    events = [
        _event("blocked", ts=now - 3600 * 48, reason="needs approval"),
    ]
    diags = kd.compute_task_diagnostics(
        task, events, [], now=now,
    )
    assert len(diags) == 1
    d = diags[0]
    assert d.kind == "stuck_in_blocked"
    assert d.severity == "warning"
    assert d.data["age_hours"] >= 48








# ---------------------------------------------------------------------------
# Severity sorting
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# Integration — runs through real kanban_db so sqlite.Row fields work
# ---------------------------------------------------------------------------


def test_engine_works_on_sqlite_row_objects(kanban_home):
    """Regression: the rule functions must handle sqlite3.Row (which
    supports mapping access but not attribute access and isn't a dict)
    as well as dataclass Task / plain dict. The API layer passes Row
    objects directly.
    """
    conn = kbc.connect()
    try:
        parent = kb.create_task(conn, title="p", assignee="w")
        real = kb.create_task(conn, title="r", assignee="x", created_by="w")
        with pytest.raises(kb.HallucinatedCardsError):
            kb.complete_task(
                conn, parent,
                summary="with phantom", created_cards=[real, "t_deadbeef1"],
            )
        # Pull Row objects the way the API helper does.
        row = conn.execute(
            "SELECT * FROM tasks WHERE id = ?", (parent,),
        ).fetchone()
        events = list(conn.execute(
            "SELECT * FROM task_events WHERE task_id = ? ORDER BY id",
            (parent,),
        ).fetchall())
        runs = list(conn.execute(
            "SELECT * FROM task_runs WHERE task_id = ? ORDER BY id",
            (parent,),
        ).fetchall())
        diags = kd.compute_task_diagnostics(row, events, runs)
        assert len(diags) == 1
        assert diags[0].kind == "hallucinated_cards"
        assert "t_deadbeef1" in diags[0].data["phantom_ids"]
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Error-tolerance: a broken rule shouldn't 500 the whole compute call
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# stranded_in_ready
#
# Surfaces ready tasks that nobody has claimed within the threshold.
# Identity-agnostic by design: catches typo'd assignees, deleted profiles,
# down external worker pools, and misconfigured dispatchers in one rule.
# ---------------------------------------------------------------------------


def test_stranded_in_ready_fires_when_age_exceeds_threshold():
    """Default threshold = 30 min. A ready task promoted 45 min ago
    with no claim should fire as a warning."""
    now = 100_000
    task = _task(status="ready", assignee="demo", claim_lock=None)
    # 45 min = 2700s, threshold = 1800s.
    events = [_event("created", ts=now - 45 * 60)]
    diags = kd.compute_task_diagnostics(task, events, [], now=now)
    stranded = [d for d in diags if d.kind == "stranded_in_ready"]
    assert len(stranded) == 1
    assert stranded[0].severity == "warning"
    assert stranded[0].data["age_seconds"] == 45 * 60
    assert stranded[0].data["assignee"] == "demo"


# routing_held: the dispatcher holds the card on purpose (quota/tier), so no
# stranded_in_ready until retry_at + threshold (intake t_e3768270).

_NOW = 100_000
_READY_AT = _NOW - 3 * 3600


def _stranded(events, now=_NOW, config=None):
    task = _task(status="ready", assignee="demo", claim_lock=None)
    diags = kd.compute_task_diagnostics(task, events, [], now=now, config=config)
    return [d for d in diags if d.kind == "stranded_in_ready"]


def _held(reason="quota_hold", ts=_READY_AT + 60, **payload):
    payload.setdefault("retry_at", _NOW + 2 * 86400)
    return _event("routing_held", ts=ts, reason=reason, **payload)


@pytest.mark.parametrize("age", [30 * 60, 2 * 3600, int(2.2 * 3600)])
def test_stranded_in_ready_quiet_while_quota_hold_pending(age):
    """Replay of t_8f70dc36: warning at 30m, error at 2h and 2.2h were false alarms."""
    events = [_event("created", ts=_NOW - age), _held(ts=_NOW - age + 43)]
    assert _stranded(events) == []


def test_stranded_in_ready_quiet_while_tier_exhausted_pending():
    assert _stranded([_event("created", ts=_READY_AT), _held("tier_exhausted")]) == []


def test_stranded_in_ready_hold_with_json_string_payload():
    ev = _held()
    ev["payload"] = json.dumps(ev["payload"])
    assert _stranded([_event("created", ts=_READY_AT), ev]) == []


def test_stranded_in_ready_hold_survives_noise_events():
    events = [_event("created", ts=_READY_AT), _held(), _event("commented", ts=_NOW - 60, body="x")]
    assert _stranded(events) == []


@pytest.mark.parametrize("events", [
    pytest.param([_event("created", ts=_READY_AT)], id="no-hold"),
    pytest.param([_event("created", ts=_READY_AT), _held(retry_at=_NOW - 31 * 60)], id="retry-overdue"),
    pytest.param([_event("created", ts=_READY_AT), _held(retry_at=None)], id="no-retry-at"),
    pytest.param([_event("created", ts=_READY_AT - 3600), _held(ts=_READY_AT - 3000),
                  _event("unblocked", ts=_READY_AT)], id="hold-streak-ended"),
    pytest.param([_event("created", ts=_READY_AT),
                  _event("respawn_guarded", ts=_READY_AT + 60, retry_at=_NOW + 3600)], id="respawn-guarded"),
])
def test_stranded_in_ready_still_fires_without_pending_hold(events):
    assert len(_stranded(events)) == 1


# Queued behind the in-flight cap: the hold has no retry_at, because the slot
# frees when a run ends (intake t_fea4e6e2).

_CAP_NOTE = "in-flight cap anthropic 8/8 (card P1)"


def _queued(ts, note=_CAP_NOTE, reason="quota_hold"):
    return _event("routing_held", ts=ts, reason=reason, note=note)


_REPLAY_EDB6E8D9 = [
    _event("promoted", ts=1797854836),
    _queued(1797854892, "in-flight cap anthropic 4/4 (card P2)"),
    _event("commented", ts=1797855707, body="x"),
]
_REPLAY_75D74A69 = [
    _event("unblocked", ts=1797937359),
    _queued(1797937385),
    _held("tier_exhausted", ts=1797949622, retry_at=1797955199),
    _queued(1797955207),
]
_REPLAY_7368B789 = [
    _event("created", ts=1797855720),
    _queued(1797855744, "in-flight cap anthropic 4/4 (card P1)"),
    _queued(1797859329),
]


@pytest.mark.parametrize("events, now", [
    pytest.param(_REPLAY_EDB6E8D9, 1797858960, id="t_edb6e8d9"),
    pytest.param(_REPLAY_75D74A69, 1797940260, id="t_75d74a69-first-hold"),
    pytest.param(_REPLAY_75D74A69, 1797955260, id="t_75d74a69-held-again"),
    pytest.param(_REPLAY_7368B789, 1797860064, id="t_7368b789"),
])
def test_stranded_in_ready_quiet_while_queued_behind_inflight_cap(events, now):
    """Replays of recorded false alarms, each with the events the card had at that instant."""
    assert _stranded([e for e in events if e["created_at"] <= now], now=now) == []


def test_stranded_in_ready_quiet_when_one_candidate_is_capped():
    note = "xai headroom 3% < 10% needs P3; in-flight cap anthropic 8/8 (card P2)"
    assert _stranded([_event("created", ts=_READY_AT), _queued(_READY_AT + 60, note)]) == []


@pytest.mark.parametrize("config, quiet_seconds", [
    pytest.param(None, 6 * 3600 + 30 * 60, id="default"),
    pytest.param({"stranded_queued_seconds": 3600}, 3600 + 30 * 60, id="override"),
])
def test_stranded_in_ready_fires_once_a_cap_hold_sits_unchanged(config, quiet_seconds):
    held_at = _READY_AT + 60
    events = [_event("created", ts=_READY_AT), _queued(held_at)]
    assert _stranded(events, now=held_at + quiet_seconds - 1, config=config) == []
    assert len(_stranded(events, now=held_at + quiet_seconds, config=config)) == 1


@pytest.mark.parametrize("events", [
    pytest.param([_queued(_READY_AT + 60, "anthropic quota mode closed needs P4 (card P2)")], id="quota-mode"),
    pytest.param([_queued(_READY_AT + 60, "no in-flight cap hit")], id="cap-not-a-prefix"),
    pytest.param([_queued(_READY_AT + 60, "")], id="empty-note"),
    pytest.param([_queued(_READY_AT + 60, reason="tier_exhausted")], id="other-reason"),
    pytest.param([_queued(_READY_AT + 60), _event("unblocked", ts=_NOW - 3600)], id="unblocked-after"),
    pytest.param([_queued(_READY_AT + 60), _event("crashed", ts=_NOW - 3600)], id="crashed-after"),
])
def test_stranded_in_ready_still_fires_when_not_queued_behind_cap(events):
    assert len(_stranded([_event("created", ts=_READY_AT), *events])) == 1




# ---------------------------------------------------------------------------
# triage_aux_unavailable rule — auto-decompose aware
# ---------------------------------------------------------------------------


def _triage_task():
    return _task(id="t_triage1", status="triage")








def test_severity_at_or_above_uses_threshold_semantics():
    assert kd.severity_at_or_above("warning", "warning") is True
    assert kd.severity_at_or_above("error", "warning") is True
    assert kd.severity_at_or_above("critical", "warning") is True
    assert kd.severity_at_or_above("critical", "error") is True
    assert kd.severity_at_or_above("warning", "error") is False
    assert kd.severity_at_or_above("error", "critical") is False
    assert kd.severity_at_or_above("mystery", "warning") is False
    assert kd.severity_at_or_above("warning", None) is True
