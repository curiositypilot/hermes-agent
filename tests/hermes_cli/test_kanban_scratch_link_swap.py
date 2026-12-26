"""Scratch cleanup never deletes through a link that is swapped in after its checks."""
import argparse
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb, kanban_db_connect as kbc, kanban_db_workspace as kbw, kanban_ops


@pytest.fixture
def conn(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    with kbc.connect_closing() as c:
        yield c


def _set(conn, tid, status, kind, path):
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET status=?, workspace_kind=?, workspace_path=? WHERE id=?",
                     (status, kind, path and str(path), tid))


def _finished(conn, path, how):
    """A finished card whose scratch folder is *path*, and the call that cleans it up."""
    tid = kb.create_task(conn, title="finished")
    _set(conn, tid, "archived" if how == "gc" else "done", "scratch", path)
    if how == "gc":
        return lambda: kanban_ops._cmd_gc(argparse.Namespace(event_retention_days=0, log_retention_days=0))
    if how == "completion":
        return lambda: kbw._cleanup_workspace(conn, tid)
    child = kb.create_task(conn, title="child", parents=[tid])
    _set(conn, child, "done", "dir", None)
    return lambda: kbw._cleanup_workspace(conn, child)


WAYS = pytest.mark.parametrize("how", ["gc", "completion", "parent"])


@WAYS
@pytest.mark.parametrize("after", ["_defer_shared_workspace_cleanup", "release_lsp_clients"])
def test_a_folder_swapped_for_a_link_after_the_checks_deletes_nothing_outside(conn, tmp_path, monkeypatch, how, after):
    precious = tmp_path / "src" / "precious"
    precious.mkdir(parents=True)
    (precious / "file").write_text("x", encoding="utf-8")
    own = kb.workspaces_root() / "t_own"
    (own / "d" / "precious").mkdir(parents=True)
    clean, real = _finished(conn, own / "d" / "precious", how), getattr(kbw, after)
    swapped = []

    def swap(*args):
        result = real(*args)
        if not swapped:
            (own / "d").rename(own / "old")
            (own / "d").symlink_to(precious.parent)
            swapped.append(1)
        return result

    monkeypatch.setattr(kbw, after, swap)
    clean()
    assert swapped and (precious / "file").exists()


@WAYS
def test_a_link_as_the_folder_itself_is_kept(conn, how):
    target = kb.workspaces_root() / "t_other"
    target.mkdir(parents=True)
    link = kb.workspaces_root() / "t_link"
    link.symlink_to(target)
    _finished(conn, link, how)()
    assert target.exists() and link.is_symlink()


@WAYS
@pytest.mark.parametrize("below", ["", "a/b"])
@pytest.mark.parametrize("relocated", [False, True])
def test_a_finished_folder_is_still_removed(conn, tmp_path, how, below, relocated):
    root = kb.workspaces_root()
    if relocated:
        (tmp_path / "disk").mkdir()
        root.parent.mkdir(parents=True, exist_ok=True)
        if root.exists():
            root.rmdir()
        root.symlink_to(tmp_path / "disk")
    folder = root / "t_x" / below
    (folder / "sub").mkdir(parents=True)
    _finished(conn, folder, how)()
    assert not folder.exists() and root.exists()
