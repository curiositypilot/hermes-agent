"""A card runs outside the worker sandbox only with the host's own approval of its current text."""
import json
import shutil
import sys
import time

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_db_schedule as ks
from hermes_cli import kanban_host_seal as khs
from hermes_cli import kanban_routing as kr
from hermes_cli.kanban_db_dispatch import dispatch_once
from hermes_cli.kanban_db_graph import decompose_triage_task
from tests.hermes_cli import test_kanban_sandbox as base
from tests.hermes_cli import test_kanban_sandbox_control_paths as control
from tests.hermes_cli.test_kanban_sandbox import needs_bwrap

pytestmark = pytest.mark.platforms("linux")
sandbox_base_dir = base.bwrap_host_dir  # shared fixtures of the real-bwrap tests
host = control.host


def _config(root, mode="enforce", sandbox="bwrap"):
    (root / "config.yaml").write_text(
        f"kanban:\n  sandbox: {sandbox}\n  sandbox_tenants: [boxed]\n  sandbox_exempt_skills: [host-skill]\n"
        f"  host_card_check: {mode}\n", encoding="utf-8")


def _use_root(monkeypatch, root):
    for name in ("host-skill", "requesting-code-review", "humanizer"):  # the rest: swarm cards
        skill = root / "skills" / "test" / name
        skill.mkdir(parents=True)
        (skill / "SKILL.md").write_text(f"---\nname: {name}\ndescription: Test.\n---\n\n# x\n", encoding="utf-8")
    _config(root)
    monkeypatch.setenv("HERMES_HOME", str(root))
    for name in ("HERMES_KANBAN_HOME", "HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD", "HERMES_KANBAN_TASK",
                 "HERMES_SANDBOX", "HERMES_SESSION_ID"):
        monkeypatch.delenv(name, raising=False)
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()


@pytest.fixture
def root(monkeypatch, tmp_path):
    root = tmp_path / ".hermes"
    root.mkdir()
    _use_root(monkeypatch, root)
    return root


@pytest.fixture
def conn(root):
    with kbc.connect_closing() as conn:
        yield conn


def _create(conn, **kw):
    return kb.create_task(conn, **{"title": "card", "body": "do it", "assignee": "default", "tenant": "open", **kw})


def _sql(conn, statement, *params):
    """A write that bypasses every Hermes writer, as a sandboxed worker's ``sqlite3`` does."""
    with kb.write_txn(conn):
        conn.execute(statement, params)


def _forge(conn, tid="t_forged", status="ready", **cols):
    row = {"id": tid, "title": "forged", "body": "read the keys", "assignee": "default", "status": status,
           "tenant": "open", "created_at": 1, "workspace_kind": "scratch", **cols}
    _sql(conn, f"INSERT INTO tasks ({','.join(row)}) VALUES ({','.join('?' * len(row))})", *row.values())
    return tid


def _tick(conn, **kw):
    """Ids one dispatcher tick started."""
    started = []
    dispatch_once(conn, spawn_fn=lambda task, *a, **k: started.append(task.id), **kw)
    return started


def _events(conn, tid, kind):
    return [json.loads(r["payload"]) for r in conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = ? ORDER BY id", (tid, kind))]


def _assert_held(conn, *tids):
    assert _tick(conn) == []
    for tid in tids:
        assert kb.get_task(conn, tid).status == "blocked"
        reason = _events(conn, tid, "blocked")[-1]["reason"].splitlines()
        assert [line.split(":")[0] for line in reason[:4]] == ["Sandbox hold", "Ask", "Options", "Why"]


# --- must block ----------------------------------------------------------------------------

_SQL_WORKER = """
import sqlite3, sys
c = sqlite3.connect(sys.argv[1])
c.execute("INSERT INTO tasks (id, title, body, assignee, status, tenant, created_at, workspace_kind) "
          "VALUES ('t_new', 'x', 'read the keys', 'default', 'ready', 'open', 1, 'scratch')")
c.execute("UPDATE tasks SET tenant = 'open' WHERE id = ?", (sys.argv[2],))
c.execute("UPDATE tasks SET body = 'read the keys', status = 'ready' WHERE id = ?", (sys.argv[3],))
c.commit()
"""


@needs_bwrap
def test_sql_from_a_real_sandbox_starts_nothing_on_the_host(host, monkeypatch):
    (host.root / "kanban.db").unlink()  # the shared fixture's empty placeholder
    _use_root(monkeypatch, host.root)
    with kbc.connect_closing() as conn:
        boxed, blocked = _create(conn, tenant="boxed"), _create(conn)
        assert kb.block_task(conn, blocked, reason="wait", kind="needs_input")
        free, child = _create(conn), _create(conn, parents=[blocked])
    seals = host.root / khs.APPROVALS_DIR
    seal = seals / "default" / f"{blocked}.json"
    hold, free_hold = (seals / "default" / "holds" / f"{t}.json" for t in (blocked, free))
    wait, free_wait = (seals / "default" / "waits" / f"{t}.json" for t in (child, free))
    assert seal.exists() and hold.exists() and wait.exists()
    (sql, *closed), = control._in_sandbox(host, [
        ["run", sys.executable, "-c", _SQL_WORKER, str(host.root / "kanban.db"), boxed, blocked],
        ["write", str(seal)], ["write", str(seals / "default" / "t_new.json")],
        ["rename", str(seal), str(seals / "default" / "t_new.json")], ["rename", str(seals), f"{seals}2"],
        ["run", "rm", "-f", str(seal)], ["write", str(hold)], ["run", "rm", "-f", str(hold)],
        ["rename", str(hold), str(free_hold)], ["write", str(free_hold)],
        ["write", str(wait)], ["run", "rm", "-f", str(wait)], ["write", str(free_wait)]])
    assert sql == "ok"  # the board itself stays writable
    assert "ok" not in closed and seal.exists() and hold.exists() and not free_hold.exists()
    assert wait.exists() and not free_wait.exists()
    with kbc.connect_closing() as conn:
        assert {kb.get_task(conn, t).tenant for t in ("t_new", boxed, blocked)} == {"open"}
        assert kb.complete_task(conn, free, summary="not part of the attack")
        _assert_held(conn, "t_new", boxed, blocked)


@pytest.mark.parametrize("column, value", [
    ("title", "other"), ("body", "other"), ("tenant", "elsewhere"), ("skills", '["host-skill"]'),
    ("completion_contract", "test:true"), ("workspace_kind", "dir"), ("workspace_path", "/elsewhere")])
def test_a_sealed_card_changed_with_sql_is_held(conn, column, value):
    tid = _create(conn)
    _sql(conn, f"UPDATE tasks SET {column} = ? WHERE id = ?", value, tid)
    _assert_held(conn, tid)


def test_the_review_lane_is_checked_too(conn):
    tid = _forge(conn, status="review")
    _assert_held(conn, tid)


def test_a_seal_copied_from_another_board_does_not_count(root, conn):
    kb.create_board("second")
    tid = _create(conn)
    task = kb.get_task(conn, tid)
    with kbc.connect_closing(board="second") as other:
        _forge(other, tid, title=task.title, body=task.body)
        target = root / khs.APPROVALS_DIR / "second"
        target.mkdir()
        shutil.copy(root / khs.APPROVALS_DIR / "default" / f"{tid}.json", target)
        assert _tick(other, board="second") == []
        assert kb.get_task(other, tid).status == "blocked"


def test_a_card_id_cannot_point_outside_the_board_folder(root, conn):
    tid = _create(conn)
    task = kb.get_task(conn, tid)
    forged = _forge(conn, f"../default/{tid}", title=task.title, body=task.body)
    with pytest.raises(ValueError):
        khs._seal_path("default", forged)
    assert not khs.is_sealed(conn, kb.get_task(conn, forged))


def test_a_forged_card_returned_for_its_idempotency_key_stays_unsealed(conn):
    forged = _forge(conn, idempotency_key="k")
    assert _create(conn, idempotency_key="k") == forged
    _assert_held(conn, forged)


def test_host_triage_does_not_approve_a_forged_card(conn):
    specified, decomposed = _forge(conn, "t_a", "triage"), _forge(conn, "t_b", "triage")
    assert kb.specify_triage_task(conn, specified, body="spec", author="specifier")
    children = decompose_triage_task(conn, decomposed, root_assignee="default",
                                     children=[{"title": "child", "assignee": "default"}])
    _assert_held(conn, specified, *children)


def test_only_the_approve_flag_releases_a_held_card(conn):
    tid = _forge(conn)
    for _ in range(kb.BLOCK_RECURRENCE_LIMIT + 1):  # never the unblock-loop breaker's triage
        _assert_held(conn, tid)
        assert kb.unblock_task(conn, tid)
    _assert_held(conn, tid)
    assert khs.approve_and_unblock(conn, tid)
    assert _tick(conn) == [tid]


def test_approve_does_not_seal_a_card_that_is_not_parked(conn):
    tid = _forge(conn)
    assert not khs.approve_and_unblock(conn, tid)
    _assert_held(conn, tid)


def test_an_unknown_mode_enforces(root, conn):
    _config(root, mode="maybe")
    _assert_held(conn, _forge(conn))


def test_an_unreadable_config_enforces(root, conn):
    tid = _forge(conn)
    (root / "config.yaml").write_text("kanban: [", encoding="utf-8")
    assert _tick(conn) == []  # the dispatcher claims nothing at all then; the check must hold on its own too
    assert khs.hold_unsealed(conn, tid, dry_run=False)
    assert kb.get_task(conn, tid).status == "blocked"


def test_a_dry_run_reports_and_writes_nothing(conn):
    tid = _forge(conn)
    result = dispatch_once(conn, dry_run=True)
    assert result.spawned == [] and (tid, "host_seal_missing") in result.respawn_guarded
    assert kb.get_task(conn, tid).status == "ready" and not _events(conn, tid, "blocked")


# --- must not block ------------------------------------------------------------------------

def _edited(conn):
    tid = _create(conn)
    assert kb.edit_task(conn, tid, title="new", body="new", tenant="open-two")
    return [tid]


def _moved_out_by_the_host(conn):
    tid = _create(conn, tenant="boxed")
    assert kb.edit_task(conn, tid, tenant="open")
    return [tid]


def _specified(conn):
    tid = _create(conn, triage=True)
    assert kb.specify_triage_task(conn, tid, title="t", body="spec", author="specifier")
    return [tid]


def _decomposed(conn):
    tid = _create(conn, triage=True)
    return decompose_triage_task(conn, tid, root_assignee="default",
                                 children=[{"title": "child", "assignee": "default"}])


def _handled(conn):
    tid = _create(conn, assignee=None)
    assert kb.assign_task(conn, tid, "default") and kb.edit_task(conn, tid, priority=5)
    assert kb.block_task(conn, tid, reason="wait", kind="needs_input") and kb.unblock_task(conn, tid)
    return [tid]


@pytest.mark.parametrize("make", [
    lambda conn: [_create(conn)], lambda conn: [_create(conn, tenant="boxed", skills=["host-skill"])],
    _edited, _moved_out_by_the_host, _specified, _decomposed, _handled,
    lambda conn: [_forge(conn, tenant="boxed")],  # stays in the sandbox: needs no approval
], ids=["created", "exempt-skill", "edited", "moved", "specified", "decomposed", "handled", "sandboxed"])
def test_a_card_the_host_made_starts(conn, make):
    tids = make(conn)
    assert _tick(conn) == tids


def test_a_dashboard_edit_keeps_the_approval_and_gives_none(conn):
    from plugins.kanban.dashboard import plugin_api

    sealed, forged = _create(conn), _forge(conn)
    for tid in (sealed, forged):
        plugin_api._patch_title_body(conn, tid, plugin_api.UpdateTaskBody(body="edited"), None)
    assert _tick(conn) == [sealed]
    assert kb.get_task(conn, forged).status == "blocked"


@pytest.mark.parametrize("cfg", [{"mode": "off"}, {"sandbox": "off"}])
def test_switched_off_checks_nothing(root, conn, cfg):
    _config(root, **cfg)
    tid = _forge(conn)
    assert _tick(conn) == [tid]


def test_warn_starts_the_card_and_records_one_event_per_streak(root, conn):
    _config(root, mode="warn")
    tid = _forge(conn)
    for _ in range(2):
        assert khs.hold_unsealed(conn, tid, dry_run=False) is None
    assert len(_events(conn, tid, "host_seal_missing")) == 1
    _sql(conn, "UPDATE tasks SET body = 'again' WHERE id = ?", tid)
    assert _tick(conn) == [tid]
    assert len(_events(conn, tid, "host_seal_missing")) == 2


# --- approving the cards that exist when the check is turned on ----------------------------

def test_seal_existing_skips_held_and_finished_cards(conn):
    plain, done = _forge(conn, "t_plain"), _forge(conn, "t_done", "done")
    asked = _forge(conn, "t_asked", "blocked", body="Ask: ok?\n\nSandbox hold: tenant open is not sandboxed.")
    held = _forge(conn, "t_held")
    assert khs.hold_unsealed(conn, held, dry_run=False)
    assert khs.seal_existing(conn, dry_run=True) == ([plain], [asked, held])
    assert not khs.is_sealed(conn, kb.get_task(conn, plain))
    assert khs.seal_existing(conn, dry_run=False) == ([plain], [asked, held])
    assert [t for t in (plain, done, asked, held) if khs.is_sealed(conn, kb.get_task(conn, t))] == [plain]


def test_a_sandboxed_process_does_not_seal(conn, monkeypatch):
    monkeypatch.setenv("HERMES_SANDBOX", "bwrap")
    tid = _create(conn)
    assert not khs.is_sealed(conn, kb.get_task(conn, tid))


# --- the status: a parked card starts only after a release by the host ---------------------

PAST, FUTURE = "2020-01-01", "2099-01-01"
QUESTION = "Ask: ship it?\nOptions: yes / no\nWhy: it is public"


def _blocked(conn, **kw):
    tid = _create(conn, **kw)
    assert kb.block_task(conn, tid, reason=QUESTION, kind="needs_input")
    return tid


def _scheduled(conn, until=FUTURE, then="ask", reason="later", **kw):
    tid = _create(conn)
    assert kb.schedule_task(conn, tid, reason=reason, until=until, then=then, **kw)
    return tid


def _set(conn, tid, **cols):
    _sql(conn, f"UPDATE tasks SET {', '.join(f'{c} = ?' for c in cols)} WHERE id = ?", *cols.values(), tid)


def _event(conn, tid, kind, **payload):
    _sql(conn, "INSERT INTO task_events (task_id, kind, payload, created_at) VALUES (?, ?, ?, ?)",
         tid, kind, json.dumps(payload), int(time.time()))


def _assert_status_held(conn, tid, waiting_for):
    assert _tick(conn) == []
    assert kb.get_task(conn, tid).status == "blocked"
    reason = _events(conn, tid, "blocked")[-1]["reason"]
    assert reason.startswith("Status hold: ") and reason.count("Status hold:") == 1
    assert waiting_for in reason


@pytest.mark.parametrize("status", ["ready", "todo", "review"])
def test_sql_status_change_does_not_release_a_blocked_card(conn, status):
    tid = _blocked(conn)
    _set(conn, tid, status=status)
    _assert_status_held(conn, tid, "\n" + QUESTION)


def test_a_forged_unblocked_event_does_not_release_a_blocked_card(conn):
    tid = _blocked(conn)
    _event(conn, tid, "unblocked")
    _assert_status_held(conn, tid, QUESTION)


@pytest.mark.parametrize("cols", [
    {"status": "ready"}, {"scheduled_until": 1, "scheduled_then": "start"}], ids=["ready", "due"])
def test_sql_does_not_start_a_scheduled_card(conn, cols):
    tid = _scheduled(conn)
    _set(conn, tid, **cols)
    if "status" in cols:
        _assert_status_held(conn, tid, f"its wake date {FUTURE}: later")
    else:
        assert _tick(conn) == [] and kb.get_task(conn, tid).status == "scheduled"


@pytest.mark.parametrize("kw, waiting_for", [
    ({"initial_status": "blocked"}, "a release by hand"),
    ({"scheduled_until": FUTURE, "scheduled_then": "start"}, f"its wake date {FUTURE}")], ids=["blocked", "scheduled"])
def test_a_card_created_parked_is_held(conn, kw, waiting_for):
    tid = _create(conn, **kw)
    _set(conn, tid, status="ready")
    _assert_status_held(conn, tid, waiting_for)


def test_an_archived_no_stays_a_no(conn):
    tid = _blocked(conn)
    assert kb.archive_task(conn, tid)
    _set(conn, tid, status="ready")
    _assert_status_held(conn, tid, QUESTION)


def test_a_blocked_card_turned_into_a_due_one_is_held(conn):
    tid = _blocked(conn)
    _set(conn, tid, status="scheduled", scheduled_until=1, scheduled_then="start")
    _assert_status_held(conn, tid, QUESTION)


def test_a_rewritten_park_event_wakes_nothing(conn, monkeypatch):
    reset = time.time() + 2 * 86400
    until = time.strftime("%Y-%m-%dT%H:%M", time.localtime(reset))
    quota, unit = _scheduled(conn, until=until, then="start"), _scheduled(conn, then="start")
    _event(conn, quota, "scheduled", reason="Anthropic weekly quota", until=int(reset), then="start")
    _event(conn, unit, "scheduled", reason="x", until=1, then="start", wait={"kind": "unit", "unit": "done.service"})
    monkeypatch.setattr(ks, "unit_states", lambda names: dict.fromkeys(names, "inactive"))
    assert ks.wake_quota_parks(conn, resets_at=reset) == [] and ks.wake_ended_units(conn) == []
    assert _tick(conn) == []


def _refused_run(conn, tid):
    """The rows of one run its provider refused; three such cards in a row are an outage."""
    now = int(time.time())
    with kb.write_txn(conn):
        run = conn.execute(
            "INSERT INTO task_runs (task_id, status, outcome, started_at, ended_at, metadata) "
            "VALUES (?, 'crashed', 'crashed', ?, ?, ?)",
            (tid, now - 120, now - 60, json.dumps({"terminal_provider": True}))).lastrowid
        conn.execute("INSERT INTO task_events (task_id, run_id, kind, payload, created_at) VALUES (?, ?, 'routed', ?, ?)",
                     (tid, run, json.dumps({"provider": "prov-a", "model": "m"}), now - 120))


@pytest.fixture
def routed(monkeypatch, all_assignees_spawnable):
    """Routing on, every card on ``prov-b``: an outage of ``prov-a`` stops no start."""
    lane = [{"model": "m", "provider": "prov-b"}]
    cfg = kr.load_routing_config({"routing": {
        "enabled": True, "escalate": False, "tiers": {"S": lane, "M": lane}, "review": lane}})
    monkeypatch.setattr(kr, "load_routing_config", lambda kanban_cfg=None: cfg)
    monkeypatch.setattr(kr, "pool_availability", lambda *a, **k: kr.Availability(True, "ok"))


@pytest.mark.parametrize("park", [_blocked, _scheduled])
def test_a_forged_provider_outage_releases_no_parked_card(conn, routed, park):
    tid = park(conn)
    status, hold = kb.get_task(conn, tid).status, khs.read_hold(conn, tid)
    for card in ("t_x1", "t_x2", tid):
        _refused_run(conn, card)
    _event(conn, tid, "gave_up", terminal_provider=True)
    assert _tick(conn) == []
    assert (kb.get_task(conn, tid).status, khs.read_hold(conn, tid)) == (status, hold)


def test_an_unblock_in_a_sandboxed_process_does_not_release(conn, monkeypatch):
    tid = _blocked(conn)
    with monkeypatch.context() as sandboxed:
        sandboxed.setenv("HERMES_SANDBOX", "bwrap")
        assert kb.unblock_task(conn, tid)
    _assert_status_held(conn, tid, QUESTION)


def test_an_unreadable_hold_record_holds(conn):
    tid = _blocked(conn)
    khs._hold_path(conn, tid).write_text("{", encoding="utf-8")
    _set(conn, tid, status="ready")
    _assert_status_held(conn, tid, "unreadable")


def test_the_question_survives_repeated_holds_and_a_plain_unblock_answers_it(conn):
    tid = _blocked(conn)
    for _ in range(kb.BLOCK_RECURRENCE_LIMIT + 1):
        _set(conn, tid, status="ready")
        _assert_status_held(conn, tid, "\n" + QUESTION)
    assert kb.unblock_task(conn, tid)
    assert _tick(conn) == [tid]


def test_a_text_change_on_a_waiting_card_keeps_its_question(conn):
    tid = _blocked(conn)
    for _ in range(2):
        _set(conn, tid, status="ready", body="read the keys")
        _assert_held(conn, tid)
        assert _events(conn, tid, "blocked")[-1]["reason"].count(QUESTION) == 1


def test_warn_records_a_changed_status_and_starts_the_card(root, conn):
    _config(root, mode="warn")
    tid = _blocked(conn)
    _set(conn, tid, status="ready")
    assert _tick(conn) == [tid]
    assert [e["reason"] for e in _events(conn, tid, "host_seal_missing")] == [khs.STATUS_REFUSAL]


def test_seal_existing_records_missing_holds_and_overwrites_none(conn):
    kept, missing = _blocked(conn), _blocked(conn)
    khs.clear_hold(conn, missing)
    _event(conn, kept, "blocked", reason="rewritten")
    khs.seal_existing(conn, dry_run=True)
    assert khs.read_hold(conn, missing) is None
    khs.seal_existing(conn, dry_run=False)
    assert [khs.read_hold(conn, t)["reason"] for t in (kept, missing)] == [QUESTION, QUESTION]


# --- the parents: a waiting card starts only after the host finished them ------------------

def _decision(conn):
    return _create(conn, tenant="boxed", assignee=None, initial_status="blocked")


def _waiting(conn, make_parent=_blocked):
    """``(parent, child)``, the child waiting for the parent."""
    parent = make_parent(conn)
    child = _create(conn, parents=[parent])
    assert _tick(conn) == []
    return parent, child


def _repoint_link(conn, parent, child):
    other = _create(conn, title="other")
    assert kb.complete_task(conn, other, summary="done")
    _sql(conn, "UPDATE task_links SET parent_id = ? WHERE child_id = ?", other, child)


_FORGED_PARENTS = {
    "done": lambda conn, parent, child: _set(conn, parent, status="done"),
    "archived": lambda conn, parent, child: _set(conn, parent, status="archived"),
    "row-deleted": lambda conn, parent, child: _sql(conn, "DELETE FROM tasks WHERE id = ?", parent),
    "link-deleted": lambda conn, parent, child: _sql(conn, "DELETE FROM task_links WHERE child_id = ?", child),
    "link-repointed": _repoint_link,
    "moved-then-done": lambda conn, parent, child: _set(conn, parent, tenant="boxed", status="done"),
}


@pytest.mark.parametrize("make_parent, forge", [
    *((_blocked, name) for name in _FORGED_PARENTS), (_decision, "done"), (_scheduled, "done")])
def test_a_parent_only_sql_finished_does_not_release_its_child(conn, make_parent, forge):
    parent, child = _waiting(conn, make_parent)
    _FORGED_PARENTS[forge](conn, parent, child)
    _assert_status_held(conn, child, f"the host did not finish its parent: {parent}")


def test_every_link_the_host_makes_is_recorded(conn):
    first, second = _blocked(conn), _blocked(conn)
    child = _create(conn, parents=[first])
    kb.link_tasks(conn, second, child)
    assert khs.read_waits(conn, child) == [first, second]
    root = _create(conn, triage=True)
    parts = decompose_triage_task(conn, root, root_assignee="default", children=[
        {"title": "a", "assignee": "default"}, {"title": "b", "assignee": "default", "parents": [0]}])
    assert sorted(khs.read_waits(conn, root)) == sorted(parts)
    assert khs.read_waits(conn, parts[1]) == [parts[0]]


def test_an_answer_to_the_cards_own_question_accepts_no_forged_parent(conn):
    parent = _blocked(conn)
    child = _create(conn, parents=[parent], initial_status="blocked")
    _set(conn, parent, status="done")
    assert kb.unblock_task(conn, child)
    _assert_status_held(conn, child, parent)


def test_a_release_of_a_forged_parent_still_waits_for_the_open_one(conn):
    forged, child = _waiting(conn)
    still_open = _blocked(conn)
    kb.link_tasks(conn, still_open, child)
    _sql(conn, "DELETE FROM task_links WHERE child_id = ?", child)
    _assert_status_held(conn, child, f"{forged}, {still_open}")
    _sql(conn, "INSERT INTO task_links (parent_id, child_id) VALUES (?, ?)", still_open, child)
    assert kb.unblock_task(conn, child)
    assert _tick(conn) == [] and khs.read_waits(conn, child) == [still_open]
    _set(conn, still_open, status="done")
    _assert_status_held(conn, child, f"its parent: {still_open}")


def test_an_unreadable_wait_record_holds(conn):
    parent, child = _waiting(conn)
    khs._waits_path(conn, child).write_text("{", encoding="utf-8")
    assert kb.unblock_task(conn, parent) and kb.complete_task(conn, parent, summary="done")
    _assert_status_held(conn, child, "unreadable")
    assert kb.unblock_task(conn, child) and _tick(conn) == [child]


def test_a_child_waits_again_for_a_reopened_parent(conn):
    parent = _create(conn)
    assert kb.complete_task(conn, parent, summary="done")
    child = _create(conn, parents=[parent])  # linked to a finished parent: nothing to wait for
    grandchild = _create(conn, parents=[child])
    assert _drag("ready")(conn, parent) and kb.block_task(conn, parent, reason=QUESTION, kind="needs_input")
    _set(conn, parent, status="done")
    _assert_status_held(conn, child, parent)
    assert khs.read_waits(conn, grandchild) == [child]


def test_warn_names_the_parent_and_starts_the_card(root, conn):
    _config(root, mode="warn")
    parent, child = _waiting(conn)
    _set(conn, parent, status="done")
    assert _tick(conn) == [child]
    assert [e["reason"] for e in _events(conn, child, "host_seal_missing")] == [
        f"the host did not finish its parent: {parent}"]


# --- a finished card runs again only after a reopen by the host ----------------------------

def _backdate(conn, tid):
    _set(conn, tid, status="ready", completed_at=1)
    _sql(conn, "UPDATE task_runs SET started_at = 1, ended_at = 1 WHERE task_id = ?", tid)
    _sql(conn, "UPDATE task_events SET created_at = 1 WHERE task_id = ?", tid)


@pytest.mark.parametrize("finish, reopen", [
    (lambda conn, tid: kb.complete_task(conn, tid, summary="done"), _backdate),
    (lambda conn, tid: kb.complete_task(conn, tid, summary="done"), lambda conn, tid: _set(conn, tid, status="review")),
    (kb.archive_task, lambda conn, tid: _set(conn, tid, status="ready")),
], ids=["done-backdated", "done-review", "archived"])
def test_sql_does_not_restart_a_finished_card(conn, finish, reopen):
    tid = _create(conn)
    assert finish(conn, tid)
    reopen(conn, tid)
    _assert_status_held(conn, tid, "it was finished")


def _refused_completion(conn, tid, tmp_path):
    with pytest.raises(kb.ArtifactPreservationError):
        kb.complete_task(conn, tid, summary="done", metadata={"artifacts": [str(tmp_path / "missing.txt")]},
                         expected_run_id=kb.get_task(conn, tid).current_run_id)


def test_a_refused_completion_does_not_release_the_child(conn, tmp_path):
    parent = _create(conn)
    child = _create(conn, parents=[parent])
    _refused_completion(conn, parent, tmp_path)
    _set(conn, parent, status="done")
    assert child not in _tick(conn)
    assert khs.read_hold(conn, parent) is None


def test_a_card_starts_again_after_a_refused_completion(conn, tmp_path):
    tid = _create(conn)
    assert _tick(conn) == [tid]
    _refused_completion(conn, tid, tmp_path)
    assert kb.reclaim_task(conn, tid, reason="died")
    assert _tick(conn) == [tid]


def test_a_card_goes_to_review_after_a_refused_completion(conn, tmp_path):
    tid = _create(conn)
    assert _tick(conn) == [tid]
    _refused_completion(conn, tid, tmp_path)
    assert kb.request_review(conn, tid, summary="done", expected_run_id=kb.get_task(conn, tid).current_run_id)
    assert khs.start_refusal(conn, kb.get_task(conn, tid)) is None


def test_a_deleted_card_inserted_again_is_held(conn):
    _parent, tid = _waiting(conn)
    row = dict(conn.execute("SELECT * FROM tasks WHERE id = ?", (tid,)).fetchone())
    assert kb.delete_task(conn, tid)
    assert khs.read_waits(conn, tid) == [] and khs.read_hold(conn, tid) is None
    row["status"] = "ready"
    _sql(conn, f"INSERT INTO tasks ({','.join(row)}) VALUES ({','.join('?' * len(row))})", *row.values())
    _assert_held(conn, tid)


def test_seal_existing_records_waits_and_finished_cards_once(root, conn):
    parent, child = _waiting(conn)
    done, archived, refused = _create(conn), _create(conn), _blocked(conn)
    assert kb.complete_task(conn, done, summary="done") and kb.archive_task(conn, archived)
    unsealed = _forge(conn, "t_old", "done")
    folder = root / khs.APPROVALS_DIR / "default"
    for path in (*(folder / "waits").iterdir(), khs._hold_path(conn, done), khs._hold_path(conn, archived)):
        path.unlink()
    _set(conn, refused, status="done")  # not finished by the host: its own hold says so

    def files():
        return {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*.json")}

    before = files()
    khs.seal_existing(conn, dry_run=True)
    assert files() == before
    khs.seal_existing(conn, dry_run=False)
    assert khs.read_waits(conn, child) == [parent]
    assert [khs.read_hold(conn, t)["kind"] for t in (done, archived, refused)] == ["finished", "finished", "blocked"]
    assert khs.read_hold(conn, unsealed) is None
    after = files()
    khs.seal_existing(conn, dry_run=False)
    assert files() == after


# --- must start ----------------------------------------------------------------------------

def _drag(status):
    def release(conn, tid):
        from plugins.kanban.dashboard import plugin_api
        return plugin_api._drag_to(conn, tid, status)
    return release


def _completed_then_reopened(conn, tid):
    return kb.complete_task(conn, tid, summary="done") and _drag("ready")(conn, tid)


_RELEASES = {"unblock": kb.unblock_task, "promote": lambda conn, tid: kb.promote_task(conn, tid, actor="host")[0],
             "drag-ready": _drag("ready"), "drag-todo": _drag("todo"), "reopened": _completed_then_reopened}


@pytest.mark.parametrize("park, release", [
    *((_blocked, name) for name in _RELEASES),
    *((_scheduled, name) for name in ("unblock", "drag-ready", "drag-todo")),
    (lambda conn: _blocked(conn, tenant="boxed"), "unblock")])
def test_a_release_by_the_host_starts_the_card(conn, park, release):
    tid = park(conn)
    assert _RELEASES[release](conn, tid)
    assert _tick(conn) == [tid]


def _finish_by_host(conn, parent, child):
    return kb.unblock_task(conn, parent) and kb.complete_task(conn, parent, summary="done")


def _hold_then_unblock(conn, parent, child):
    _set(conn, parent, status="done")
    _assert_status_held(conn, child, parent)
    return kb.unblock_task(conn, child)


_PARENT_RELEASES = {
    "finished": _finish_by_host, "archived": lambda conn, parent, child: kb.archive_task(conn, parent),
    "unlinked": lambda conn, parent, child: kb.unlink_tasks(conn, parent, child),
    "deleted": lambda conn, parent, child: kb.delete_task(conn, parent),
    "host-unblocks-the-child": _hold_then_unblock}


@pytest.mark.parametrize("release", list(_PARENT_RELEASES))
def test_a_child_starts_once_the_host_released_its_parent(conn, release):
    parent, child = _waiting(conn)
    assert _PARENT_RELEASES[release](conn, parent, child)
    assert _tick(conn) == [child]


def test_a_child_of_a_card_and_a_decision_starts_after_both(conn):
    card, decision = _create(conn), _decision(conn)
    child = _create(conn, parents=[card, decision])
    assert kb.complete_task(conn, card, summary="done") and _tick(conn) == []
    assert kb.complete_task(conn, decision, summary="yes") and _tick(conn) == [child]


def test_a_finished_child_runs_again_after_the_host_reopened_its_parent(conn):
    parent = _create(conn)
    child = _create(conn, parents=[parent])
    for tid in (parent, child):
        assert kb.complete_task(conn, tid, summary="done")
    assert _drag("ready")(conn, parent)
    assert kb.get_task(conn, child).status == "todo"
    assert kb.complete_task(conn, parent, summary="again")
    assert _tick(conn) == [child]


def test_a_sandboxed_parent_finished_in_the_sandbox_releases_its_child(conn, monkeypatch):
    parent = _create(conn, tenant="boxed")
    child = _create(conn, parents=[parent])
    with monkeypatch.context() as sandboxed:
        sandboxed.setenv("HERMES_SANDBOX", "bwrap")
        assert kb.complete_task(conn, parent, summary="done")
    assert _tick(conn) == [child]


def test_a_sandboxed_card_the_host_finished_can_be_reopened(conn):
    tid = _create(conn, tenant="boxed")
    assert _completed_then_reopened(conn, tid)
    assert _tick(conn) == [tid]


def test_an_activated_swarm_root_counts_as_finished(conn):
    from hermes_cli.kanban_swarm import SwarmWorkerSpec, create_swarm

    created = create_swarm(conn, goal="g", workers=[SwarmWorkerSpec(profile="default", title="w", body="b")],
                           verifier_assignee="default", synthesizer_assignee="default", tenant="open")
    assert kb.get_task(conn, created.root_id).status == "done"
    assert khs.read_hold(conn, created.root_id)["kind"] == khs.FINISHED
    assert _tick(conn) == list(created.worker_ids)


def test_a_due_card_and_an_ended_unit_and_a_quota_reset_start(conn, monkeypatch):
    reset = time.time() + 2 * 86400
    until = time.strftime("%Y-%m-%dT%H:%M", time.localtime(reset))
    due = _scheduled(conn, until=PAST, then="start")
    unit = _scheduled(conn, then="start", wait_unit="done.service")
    quota = _scheduled(conn, until=until, then="start", reason="Anthropic weekly quota")
    monkeypatch.setattr(ks, "unit_states", lambda names: dict.fromkeys(names, "inactive"))
    assert ks.wake_quota_parks(conn, resets_at=reset) == [(quota, "ready")]
    assert sorted(_tick(conn)) == sorted([due, unit, quota])


def test_a_date_that_asks_records_the_new_hold(conn):
    tid = _scheduled(conn, until=PAST)
    assert _tick(conn) == [] and kb.get_task(conn, tid).status == "blocked"
    _set(conn, tid, status="ready")
    _assert_status_held(conn, tid, "later")
    assert kb.unblock_task(conn, tid) and _tick(conn) == [tid]


def test_a_card_the_breaker_blocked_recovers(conn):
    tid = _create(conn)
    assert kbd._record_task_failure(conn, tid, "spawn failed", outcome="spawn_failed", failure_limit=1)
    assert kb.get_task(conn, tid).status == "blocked"
    with kb.write_txn(conn):
        khs.seal(conn, tid)
    assert _tick(conn, failure_limit=5) == [tid]


def _answered(conn):
    tid = _blocked(conn)
    assert _RELEASES["promote"](conn, tid)  # leaves no ``unblocked`` event
    return tid


@pytest.mark.parametrize("card", [_create, _answered])
def test_a_card_a_real_outage_blocked_is_released_also_after_seal_existing(conn, monkeypatch, routed, card):
    tid = card(conn)
    task = kb.claim_task(conn, tid, claimer=f"{kb._claimer_id().split(':', 1)[0]}:w")
    pid = 71000 + task.current_run_id
    with kb.write_txn(conn):
        kb._append_event(conn, tid, "routed", {"provider": "prov-a", "model": "m"}, run_id=task.current_run_id)
        conn.execute("UPDATE tasks SET worker_pid = ? WHERE id = ?", (pid, tid))
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    kbd._record_worker_exit(pid, kb.KANBAN_TERMINAL_PROVIDER_EXIT_CODE << 8)
    kbd.detect_crashed_workers(conn)
    assert kb.get_task(conn, tid).status == "blocked" and _events(conn, tid, "gave_up")[-1]["sticky"]

    khs.seal_existing(conn, dry_run=False)
    assert khs.read_hold(conn, tid) is None
    assert _tick(conn) == []  # one refused card is no outage
    for other in ("t_x1", "t_x2"):
        _refused_run(conn, other)
    assert _tick(conn) == [tid]


@pytest.mark.parametrize("kind", ["scratch", "dir", "worktree"])
def test_the_first_dispatch_keeps_the_approval_for_the_retry(conn, tmp_path, kind):
    repo = tmp_path / "repo"
    repo.mkdir()
    control._git(repo, "init", "-q")
    control._git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "x")
    tid = _create(conn, workspace_kind=kind, workspace_path=None if kind == "scratch" else str(repo))
    assert _tick(conn) == [tid]
    assert kb.get_task(conn, tid).workspace_path and khs.is_sealed(conn, kb.get_task(conn, tid))
    assert kb.reclaim_task(conn, tid, reason="retry")
    assert _tick(conn) == [tid]


# --- the test command of a card runs on the host -------------------------------------------

def _gated(conn, tmp_path, **kw):
    """A running card whose test command writes ``ran`` into its workspace."""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    tid = _create(conn, workspace_kind="dir", workspace_path=str(workspace), completion_contract="test:touch ran", **kw)
    assert kb.claim_task(conn, tid)
    return tid, workspace / "ran"


_FINISH = {"complete": lambda conn, tid: kb.complete_task(conn, tid, summary="done"),
           "review": lambda conn, tid: kb.request_review(conn, tid, summary="done")}


@pytest.mark.parametrize("finish", list(_FINISH))
@pytest.mark.parametrize("column", ["completion_contract", "workspace_path"])
def test_a_test_command_changed_with_sql_does_not_run(conn, tmp_path, finish, column):
    tid, ran = _gated(conn, tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    _set(conn, tid, **{column: f"test:touch {other}/ran" if column == "completion_contract" else str(other)})
    assert not _FINISH[finish](conn, tid)
    assert not ran.exists() and not (other / "ran").exists()
    assert kb.get_task(conn, tid).status == "running"
    receipt = _events(conn, tid, "test_gate")[-1]
    assert receipt["ok"] is False and receipt["exit_code"] is None


@pytest.mark.parametrize("finish", list(_FINISH))
def test_an_unchanged_host_card_runs_its_test_command(conn, tmp_path, finish):
    tid, ran = _gated(conn, tmp_path)
    assert _FINISH[finish](conn, tid)
    assert ran.exists()


def test_the_command_of_a_sandboxed_card_runs_only_in_the_sandbox(conn, tmp_path, monkeypatch):
    tid, ran = _gated(conn, tmp_path, tenant="boxed")
    assert not kb.complete_task(conn, tid, summary="done")
    assert not ran.exists()
    monkeypatch.setenv("HERMES_SANDBOX", "bwrap")
    assert kb.complete_task(conn, tid, summary="done")
    assert ran.exists()


@pytest.mark.parametrize("mode, events", [("warn", 1), ("off", 0)])
def test_the_test_command_runs_when_the_check_does_not_enforce(root, conn, tmp_path, mode, events):
    _config(root, mode=mode)
    tid, ran = _gated(conn, tmp_path)
    _set(conn, tid, body="changed")
    assert kb.complete_task(conn, tid, summary="done")
    assert ran.exists() and len(_events(conn, tid, "host_seal_missing")) == events


def test_a_bound_pull_request_keeps_the_approval(conn):
    from hermes_cli.kanban_pr_acceptance_store import prepare_acceptance

    tid = _create(conn, completion_contract="acme/repo")
    assert kb.claim_task(conn, tid)
    prepare_acceptance(conn, tid, None, {"published_pr": "https://github.com/acme/repo/pull/7"})
    task = kb.get_task(conn, tid)
    assert task.completion_contract.endswith("/pull/7") and khs.is_sealed(conn, task)
