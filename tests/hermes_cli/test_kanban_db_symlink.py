"""A kanban.db moved behind a symlink is one board with one set of lock files."""
import sqlite3
import zipfile
from contextlib import closing
from pathlib import Path

import pytest

from hermes_cli import backup, backup_restore
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli.backup_restore import _import_db_member

pytestmark = pytest.mark.platforms("posix")


@pytest.fixture
def home(tmp_path, monkeypatch):
    root = tmp_path / "hermes"
    (root / "kanban" / "db").mkdir(parents=True)
    for var in ("HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD", "HERMES_KANBAN_TASK"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(root))
    return root


def _titles(path):
    with closing(sqlite3.connect(path)) as conn:
        return [r[0] for r in conn.execute("SELECT title FROM tasks ORDER BY title")]


def test_link_and_pin_resolve_to_one_path_and_one_lock(home, monkeypatch):
    link, real = home / "kanban.db", home / "kanban" / "db" / "kanban.db"
    link.symlink_to("kanban/db/kanban.db")
    assert kb.kanban_db_path() == real.resolve()
    kbc.connect().close()
    for pin in (link, real):
        monkeypatch.setenv("HERMES_KANBAN_DB", str(pin))
        assert kb.kanban_db_path() == real.resolve()
        kbc.connect().close()
    assert link.is_symlink()
    assert not list(home.glob("kanban.db.*")) and not list(home.glob("kanban.db-*"))


def test_a_plain_path_is_returned_unchanged(home, tmp_path, monkeypatch):
    assert kb.kanban_db_path() == home / "kanban.db"
    # Unchanged means not resolved either: a symlinked parent folder stays in the path.
    (tmp_path / "alias").symlink_to(home)
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "alias" / "kanban.db"))
    assert kb.kanban_db_path() == tmp_path / "alias" / "kanban.db"


@pytest.mark.parametrize("page_copy_fails", [False, True])
def test_quick_snapshot_and_restore_keep_the_link_and_the_rows(home, monkeypatch, page_copy_fails):
    link, real = home / "kanban.db", home / "kanban" / "db" / "kanban.db"
    link.symlink_to("kanban/db/kanban.db")
    with closing(kbc.connect()) as conn:
        kb.create_task(conn, title="before")
    snap = backup.create_quick_snapshot(hermes_home=home)
    assert snap
    with closing(kbc.connect()) as conn:
        kb.create_task(conn, title="after")
    if page_copy_fails:  # the unlink+move fallback is what could replace the link
        for path in home.glob("kanban/db/kanban.db*"):
            path.unlink()
        real.write_bytes(b"not a database" * 500)
    assert backup.restore_quick_snapshot(snap, hermes_home=home)
    assert link.is_symlink() and not real.is_symlink()
    assert _titles(real) == _titles(link) == ["before"]


@pytest.mark.parametrize("onto_moved", [False, True])
def test_full_backup_of_a_moved_board_restores_to_a_visible_board(home, tmp_path, monkeypatch, onto_moved):
    link = home / "kanban.db"
    link.symlink_to("kanban/db/kanban.db")
    with closing(kbc.connect()) as conn:
        kb.create_task(conn, title="before")
    files = {rel.as_posix(): path for path, rel in backup._iter_backup_files(home, tmp_path / "out.zip")}
    assert files["kanban.db"] == home / "kanban" / "db" / "kanban.db" and "kanban/db/kanban.db" not in files
    archive = tmp_path / "out.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        backup._zip_sqlite_snapshot(zf, files["kanban.db"], Path("kanban.db"), archive)

    target = home if onto_moved else tmp_path / "fresh"
    target.mkdir(exist_ok=True)
    if onto_moved:
        with closing(kbc.connect()) as conn:
            kb.create_task(conn, title="after")
    with zipfile.ZipFile(archive) as zf:
        _import_db_member(zf, "kanban.db", target / "kanban.db", 0o600)
    assert (target / "kanban.db").is_symlink() is onto_moved
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(target))
    assert _titles(kb.kanban_db_path()) == ["before"]


def test_restore_refuses_while_the_file_behind_the_link_is_held(home, monkeypatch):
    link, real = home / "kanban.db", home / "kanban" / "db" / "kanban.db"
    link.symlink_to("kanban/db/kanban.db")
    seen = []
    monkeypatch.setattr(backup_restore, "_foreign_db_holder_pids", lambda path: seen.append(path) or [4242])
    with closing(kbc.connect()) as conn:
        kb.create_task(conn, title="before")
    snap = backup.create_quick_snapshot(hermes_home=home)
    for path in home.glob("kanban/db/kanban.db*"):
        path.unlink()
    real.write_bytes(b"not a database" * 500)
    backup.restore_quick_snapshot(snap, hermes_home=home)
    assert seen and set(seen) == {real.resolve()}
    assert link.is_symlink() and real.read_bytes().startswith(b"not a database")
