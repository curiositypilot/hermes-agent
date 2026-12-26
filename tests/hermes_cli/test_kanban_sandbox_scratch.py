"""A sandboxed worker cannot change another card's scratch folder; the host removes finished ones."""
import os
import subprocess
import sys
import time

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_db_workspace as kbw
from hermes_cli import kanban_sandbox as kbs
from hermes_cli.config import _HERMES_HOME_SUBDIRS
from tests.hermes_cli import test_kanban_host_seal as seal
from tests.hermes_cli import test_kanban_sandbox as base
from tests.hermes_cli import test_kanban_sandbox_control_paths as control
from tests.hermes_cli import test_kanban_sandbox_workspace as workspace
from tests.hermes_cli.test_kanban_sandbox import _fake_host, needs_bwrap
from tests.hermes_cli.test_kanban_sandbox_control_paths import _in_sandbox

pytestmark = pytest.mark.platforms("linux")
sandbox_base_dir = base.bwrap_host_dir  # shared fixtures: a base dir outside the masked /tmp,
host = control.host                     # a host with the board moved and not moved,
root, conn = seal.root, seal.conn       # and a temporary board

DEFAULT, NAMED = "kanban/workspaces", "kanban/boards/x/workspaces"
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(kbs.__file__)))


def _sh(script):
    return ["run", "sh", "-c", script]


def _folder(path, text="original\n"):
    path.mkdir(parents=True, exist_ok=True)
    (path / "run.sh").write_text(text)
    return path


# --- the sandbox ----------------------------------------------------------------------------

@needs_bwrap
@pytest.mark.parametrize("own", [DEFAULT, NAMED])
def test_other_cards_folders_are_read_only_and_the_own_one_is_not(host, own):
    root, ws = host.root, _folder(host.root / own / "t_a")
    others = [_folder(root / DEFAULT / "t_b"), _folder(root / NAMED / "t_c")]
    refused = [_sh(f"mv {root / d} {root / d}2") for d in ("kanban", DEFAULT, "kanban/boards", "kanban/boards/x", NAMED)]
    for other in others:
        refused += [_sh(f"echo changed > {other}/run.sh"), _sh(f"rm {other}/run.sh"), ["write", f"{other}/new"],
                    ["rename", str(other), f"{other}2"], ["write", f"{other.parent}/t_next/f"],
                    _sh(f"ln -s {ws} {other.parent}/t_next")]
    allowed = [["write", str(ws / "sub" / "f")], _sh(f"echo changed > {ws}/run.sh"),
               *(_sh(f"grep -q original {other}/run.sh") for other in others)]
    late = [root / DEFAULT / "t_late", root / NAMED / "t_late"]

    got_refused, got_allowed, got_late = _in_sandbox(
        host, refused, allowed, [["write", str(folder / "f")] for folder in late], workspace=ws,
        between=lambda: [_folder(folder) for folder in late])

    assert [step for step, result in zip(refused, got_refused) if result == "ok"] == []
    assert got_allowed == ["ok"] * len(allowed)
    assert all("Read-only" in result for result in got_late), got_late
    assert [(other / "run.sh").read_text() for other in others] == ["original\n"] * 2
    assert not any((other.parent / "t_next").exists() for other in others)


@needs_bwrap
@pytest.mark.parametrize("own", [DEFAULT, NAMED])
def test_logs_own_attachments_and_both_board_databases_stay_writable(host, monkeypatch, own):
    ws = _folder(host.root / own / "t_a")
    for name in (NAMED, *_HERMES_HOME_SUBDIRS):  # the host makes the home folders at boot, a worker only checks them
        (host.root / name).mkdir(parents=True, exist_ok=True)
    boards = [host.root / "kanban.db", host.root / "kanban" / "boards" / "x" / "kanban.db"]
    create = ("import sys; from hermes_cli import kanban_db as kb, kanban_db_connect as kbc\n"
              "conn = kbc.connect(kb.kanban_db_path()); kb.create_task(conn, title='from the worker'); conn.close()")
    steps = [["write", str(host.root / "kanban" / d / "f")] for d in ("logs", "attachments/t_a", "boards/x/logs")]
    for board in boards:
        monkeypatch.setenv("HERMES_KANBAN_DB", str(board))
        kbc.connect().close()
        steps.append(["run", "env", f"HERMES_KANBAN_DB={board}", f"HERMES_HOME={host.root}", f"PYTHONPATH={_REPO}",
                      sys.executable, "-c", create])
    (got,) = _in_sandbox(host, steps, workspace=ws, own_records=[host.root / "kanban" / "attachments" / "t_a"])
    assert got == ["ok"] * len(steps)
    for board in boards:
        monkeypatch.setenv("HERMES_KANBAN_DB", str(board))
        with kbc.connect_closing() as board_conn:
            assert [r[0] for r in board_conn.execute("SELECT title FROM tasks")] == ["from the worker"]


@needs_bwrap
def test_worktree_and_listed_folder_cards_work_but_not_in_scratch_folders(host):
    other = _folder(host.root / DEFAULT / "t_b")
    app = workspace._repo(host.home / "src" / "app")
    agent = workspace._repo(host.root / "hermes-agent")
    fork = agent / ".worktrees" / "t_1"
    control._git(agent, "worktree", "add", "-q", str(fork), "-b", "t_1")
    for ws, listed in ((fork, []), (app, [app])):
        steps = [*workspace._commit_steps(ws), ["write", str(other / "f")]]
        got, _warning = workspace._work(host, ws, steps, listed)
        assert got[:-1] == ["ok"] * (len(steps) - 1) and "Read-only" in got[-1], (ws, got)


@needs_bwrap
def test_a_card_may_still_work_in_another_cards_folder(host):
    shared = _folder(host.root / DEFAULT / "t_b")
    (got,) = _in_sandbox(host, [["write", str(shared / "f")]], workspace=shared)
    assert got == ["ok"]


@needs_bwrap
@pytest.mark.parametrize("place", ["another card", "own card"])
def test_a_git_file_opens_only_a_git_dir_of_the_same_card(host, place):
    """A worker writes its own `.git` file, so it must not name another card's clone as the git dir to bind."""
    ws = host.ws if place == "another card" else host.ws / "tree"
    repo = workspace._repo((host.root / DEFAULT / "t_b" if place == "another card" else host.ws) / "repo")
    ws.mkdir(exist_ok=True)
    (ws / ".git").write_text(f"gitdir: {repo / '.git'}\n")
    (got,), warning = workspace._work(host, ws, [["write", str(repo / ".git" / "f")]])
    if place == "own card":
        assert got == "ok" and "git dir" not in warning
    else:
        assert "Read-only" in got and str(repo / ".git") in warning


@pytest.mark.parametrize("link", ["kanban", "kanban/boards", DEFAULT, NAMED])
def test_a_link_in_place_of_a_kanban_folder_raises(tmp_path, link):
    root, elsewhere = tmp_path / ".hermes", tmp_path / "elsewhere"
    elsewhere.mkdir()
    (root / link).parent.mkdir(parents=True)
    (root / link).symlink_to(elsewhere)
    with pytest.raises(kbs.SandboxUnavailable, match=f"{root / link} is a symlink"):
        kbs.scratch_workspace_binds(root)
    assert list(elsewhere.iterdir()) == []


def test_a_linked_board_entry_is_skipped(tmp_path):
    host = _fake_host(tmp_path)
    boards = host.root / "kanban" / "boards"
    (boards / "real").mkdir(parents=True)
    (boards / "linked").symlink_to(host.home)
    binds = kbs.scratch_workspace_binds(host.root)
    assert str(boards / "real" / "workspaces") in binds
    assert str(boards / "linked") not in binds and not (host.home / "workspaces").exists()


# --- the host removes finished folders ------------------------------------------------------

def _card(conn, folder=None, *, status="done", kind="scratch", parents=()):
    """A card in ``status`` whose folder exists, as after a sandboxed worker's own cleanup did nothing."""
    tid = seal._create(conn, parents=parents)
    folder = _folder(folder or kb.workspaces_root() / tid)
    seal._sql(conn, "UPDATE tasks SET status = ?, workspace_kind = ?, workspace_path = ? WHERE id = ?",
              status, kind, str(folder), tid)
    return tid, folder


def _reap(conn, *tids):
    """One reaper pass after a run of each card whose worker is gone and whose grace time has passed."""
    gone = subprocess.Popen(["true"])
    gone.wait()
    for tid in tids:
        seal._sql(conn, "INSERT INTO task_runs (task_id, status, claim_lock, worker_pid, worker_started_at, started_at,"
                        " ended_at) VALUES (?, 'done', ?, ?, 1, 1, ?)",
                  tid, kb._claimer_id(), gone.pid, int(time.time()) - 86400)
    kbd.reap_terminal_workers(conn)
    assert conn.execute("SELECT COUNT(*) FROM task_runs WHERE worker_pid IS NOT NULL").fetchone()[0] == 0


def test_one_pass_removes_the_childs_and_the_finished_parents_folder(conn):
    parent, parent_dir = _card(conn)
    child, child_dir = _card(conn, parents=[parent])
    events = conn.execute("SELECT COUNT(*) FROM task_events").fetchone()[0]
    _reap(conn, child)
    assert not parent_dir.exists() and not child_dir.exists()
    assert conn.execute("SELECT COUNT(*) FROM task_events").fetchone()[0] == events


def test_a_parent_with_another_active_child_is_kept(conn):
    parent, parent_dir = _card(conn)
    child, child_dir = _card(conn, parents=[parent])
    _card(conn, status="ready", parents=[parent])
    _reap(conn, child)
    assert parent_dir.exists() and not child_dir.exists()


@pytest.mark.parametrize("status", ["blocked", "review", "ready"])
def test_an_unfinished_card_keeps_its_folder(conn, status):
    tid, folder = _card(conn, status=status)
    _reap(conn, tid)
    assert folder.exists()


def test_shared_unmanaged_and_worktree_folders_are_kept(conn, tmp_path):
    shared, shared_dir = _card(conn)
    _card(conn, shared_dir, status="ready")
    outside, outside_dir = _card(conn, tmp_path / "project")
    whole, whole_dir = _card(conn, kb.workspaces_root())
    tree, tree_dir = _card(conn, kind="worktree")
    listed, listed_dir = _card(conn, kind="dir")
    _reap(conn, shared, outside, whole, tree, listed)
    assert all(d.exists() for d in (shared_dir, outside_dir, whole_dir, tree_dir, listed_dir))


@pytest.mark.parametrize("below", ["", "d/precious"])
def test_a_finished_row_that_names_another_cards_folder_removes_nothing(conn, below):
    """A worker can edit rows with SQL: the other card's own row names no path, so nothing marks it as in use."""
    other, other_dir = _card(conn, status="running")
    seal._sql(conn, "UPDATE tasks SET workspace_path = NULL WHERE id = ?", other)
    finished, target = _card(conn, other_dir / below)
    _reap(conn, finished)
    assert (target / "run.sh").exists() and (other_dir / "run.sh").exists()


def test_a_finished_row_that_is_a_link_to_another_folder_removes_nothing(conn, tmp_path):
    target = _folder(tmp_path / "project")
    finished, folder = _card(conn)
    (folder / "run.sh").unlink()
    folder.rmdir()
    folder.symlink_to(target)
    _reap(conn, finished)
    assert (target / "run.sh").exists()


@pytest.mark.parametrize("where", ["named board", "configured root"])
def test_a_finished_folder_in_every_workspaces_root_is_removed(conn, tmp_path, monkeypatch, where):
    top = kb.kanban_home() / NAMED
    if where == "configured root":
        top = tmp_path / "elsewhere"
        monkeypatch.setenv("HERMES_KANBAN_WORKSPACES_ROOT", str(top))
    tid = _card(conn)[0]
    folder = _folder(top / tid)
    seal._sql(conn, "UPDATE tasks SET workspace_path = ? WHERE id = ?", str(folder), tid)
    _reap(conn, tid)
    assert not folder.exists() and top.exists()


@pytest.mark.parametrize("value", workspace._NOT_A_PATH)
def test_a_value_that_is_no_path_does_not_stop_the_cleanup(conn, value):
    bad, _ = _card(conn)
    child, child_dir = _card(conn, parents=[bad])
    parent, parent_dir = _card(conn)
    seal._sql(conn, "INSERT INTO task_links (parent_id, child_id) VALUES (?, ?)", parent, child)
    seal._sql(conn, "UPDATE tasks SET workspace_path = ? WHERE id = ?", value, bad)
    _reap(conn, child)
    assert not child_dir.exists() and not parent_dir.exists()


def test_a_cleanup_error_does_not_stop_the_reaper(conn, monkeypatch):
    bad, bad_dir = _card(conn)
    good, good_dir = _card(conn)
    real = kbw._is_managed_scratch_path

    def fail_on_bad(path):
        if path == bad_dir:
            raise OSError("disk")
        return real(path)

    monkeypatch.setattr(kbw, "_is_managed_scratch_path", fail_on_bad)
    _reap(conn, bad, good)
    assert bad_dir.exists() and not good_dir.exists()


@needs_bwrap
def test_the_host_removes_what_a_sandboxed_card_could_not(host, monkeypatch):
    """The whole path: a sandboxed worker completes its card, then the dispatcher's reaper cleans up."""
    for name in ("HERMES_KANBAN_HOME", "HERMES_KANBAN_BOARD", "HERMES_KANBAN_TASK", "HERMES_KANBAN_WORKSPACES_ROOT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HERMES_HOME", str(host.root))
    monkeypatch.setenv("HERMES_KANBAN_DB", str(host.root / "kanban.db"))
    complete = ("import sys; from hermes_cli import kanban_db as kb, kanban_db_connect as kbc\n"
                "conn = kbc.connect(kb.kanban_db_path()); assert kb.complete_task(conn, sys.argv[1], result='ok')")
    with kbc.connect_closing() as conn:
        parent, parent_dir = _card(conn)
        child, child_dir = _card(conn, status="ready", parents=[parent])
        (got,) = _in_sandbox(host, [["run", "env", f"HERMES_KANBAN_DB={host.root / 'kanban.db'}",
                                     f"HERMES_HOME={host.root}", f"PYTHONPATH={_REPO}", sys.executable, "-c", complete,
                                     child]], workspace=child_dir)
        assert got == ["ok"] and kb.get_task(conn, child).status == "done"
        assert (parent_dir / "run.sh").exists()
        _reap(conn, child)
    assert not parent_dir.exists() and not child_dir.exists()


@needs_bwrap
def test_the_selftest_checks_scratch_folders_and_leaves_none_behind(host, monkeypatch):
    import io
    import json

    monkeypatch.setattr("pathlib.Path.home", lambda: host.home)
    for key, value in {**host.env, "HERMES_KANBAN_DB": str(host.root / "kanban.db")}.items():
        monkeypatch.setenv(key, value)
    before, out = set((host.root / DEFAULT).iterdir()), io.StringIO()
    kbs.run_selftest(hermes_root=host.root, as_json=True, stream=out)
    ok = {r["check"]: r["ok"] for r in json.loads(out.getvalue())["checks"]}
    assert ok["own scratch folder writable"] and ok["another card's scratch folder read-only"]
    assert set((host.root / DEFAULT).iterdir()) == before
