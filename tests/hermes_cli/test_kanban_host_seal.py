"""A card runs outside the worker sandbox only with the host's own approval of its current text."""
import json
import shutil
import sys

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_host_seal as khs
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
    skill = root / "skills" / "test" / "host-skill"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: host-skill\ndescription: Test.\n---\n\n# x\n", encoding="utf-8")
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
    seals = host.root / khs.APPROVALS_DIR
    seal = seals / "default" / f"{blocked}.json"
    assert seal.exists()
    (sql, *closed), = control._in_sandbox(host, [
        ["run", sys.executable, "-c", _SQL_WORKER, str(host.root / "kanban.db"), boxed, blocked],
        ["write", str(seal)], ["write", str(seals / "default" / "t_new.json")],
        ["rename", str(seal), str(seals / "default" / "t_new.json")], ["rename", str(seals), f"{seals}2"],
        ["run", "rm", "-f", str(seal)]])
    assert sql == "ok"  # the board itself stays writable
    assert "ok" not in closed and seal.exists()
    with kbc.connect_closing() as conn:
        assert {kb.get_task(conn, t).tenant for t in ("t_new", boxed, blocked)} == {"open"}
        _assert_held(conn, "t_new", boxed, blocked)


@pytest.mark.parametrize("column, value", [
    ("title", "other"), ("body", "other"), ("tenant", "elsewhere"), ("skills", '["host-skill"]')])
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
