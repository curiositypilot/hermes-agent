"""A killed ``git worktree add`` must not become a worker's workspace.

The dispatcher killed a slow checkout and the retry reused what was left: a worktree that is locked,
has no index, and in which git shows every file as a staged deletion. Real git on small repos; a
``git`` wrapper first on PATH turns ``worktree add`` into that killed checkout.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_workspace as kbw
from hermes_cli._subprocess_compat import posix_is_zombie
from tests.waiting import wait_until

BRANCH = "wt/t_x"


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(cwd), "-c", "user.name=T", "-c", "user.email=t@example.com",
         "-c", "commit.gpgsign=false", *args],
        check=True, capture_output=True, text=True,
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path) -> Path:
    path = tmp_path / "repo"
    path.mkdir()
    _git(path, "init", "-b", "main")
    for name in ("a.txt", "b.txt"):
        (path / name).write_text(f"{name}\n", encoding="utf-8")
    _git(path, "add", ".")
    _git(path, "commit", "-m", "init")
    return path


@pytest.fixture
def target(repo) -> Path:
    return repo / ".worktrees" / "t_x"


def _admin(tree: Path) -> Path:
    return Path(_git(tree, "rev-parse", "--absolute-git-dir"))


def _make_half_made(tree: Path) -> None:
    """Put a finished worktree into the state a killed checkout leaves behind."""
    admin = _admin(tree)
    (admin / "index").unlink()
    (admin / "locked").write_text("initializing\n", encoding="utf-8")
    (tree / "b.txt").unlink()
    assert _git(tree, "status", "--porcelain").startswith("D ")


def _assert_finished(tree: Path) -> None:
    admin = _admin(tree)
    assert (admin / "index").exists()
    assert not (admin / "locked").exists()
    assert _git(tree, "status", "--porcelain") == ""
    assert (tree / "b.txt").read_text(encoding="utf-8") == "b.txt\n"


def _wrap_git(tmp_path: Path, monkeypatch, on_add: str) -> None:
    """Put a ``git`` first on PATH that runs shell *on_add* for ``worktree add``."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    real = shlex.quote(shutil.which("git") or "git")
    script = bin_dir / "git"
    script.write_text(
        f'#!/bin/sh\nreal={real}\ncase " $* " in\n*" worktree add "*) ;;\n*) exec "$real" "$@" ;;\nesac\n{on_add}\n',
        encoding="utf-8",
    )
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")


@pytest.fixture
def hanging_add(tmp_path, target, monkeypatch):
    """``worktree add`` leaves a half-made tree and hangs; yields the pid file of its child."""
    pid_file = tmp_path / "child.pid"
    tree = shlex.quote(str(target))
    with monkeypatch.context() as patch:
        _wrap_git(tmp_path, patch, (
            '"$real" "$@" || exit\n'
            f'admin=$("$real" -C {tree} rev-parse --absolute-git-dir)\n'
            'rm "$admin/index"; echo initializing > "$admin/locked"\n'
            f"sleep 30 &\necho $! > {shlex.quote(str(pid_file))}\nwait"
        ))
        patch.setattr(kbw, "_WORKTREE_ADD_TIMEOUT", 3)
        yield pid_file, patch


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return not posix_is_zombie(pid)


@pytest.mark.platforms("posix")
def test_retry_after_a_killed_add_gets_a_finished_tree(repo, target, hanging_add):
    _pid_file, patch = hanging_add
    with pytest.raises(subprocess.TimeoutExpired):
        kbw._ensure_git_worktree(repo, target, BRANCH)
    patch.undo()  # git is fast again

    kbw._ensure_git_worktree(repo, target, BRANCH)

    _assert_finished(target)
    assert _git(target, "branch", "--show-current") == BRANCH


@pytest.mark.platforms("posix")
def test_timeout_kills_the_checkout_children(repo, target, hanging_add):
    pid_file, _patch = hanging_add
    with pytest.raises(subprocess.TimeoutExpired):
        kbw._ensure_git_worktree(repo, target, BRANCH)

    child = int(pid_file.read_text())
    wait_until(lambda: not _alive(child), what="the checkout child to die")
    assert not target.exists()


@pytest.mark.platforms("posix")
def test_timed_out_add_keeps_the_commits_on_the_branch(repo, target, hanging_add):
    earlier = _git(repo, "commit-tree", "HEAD^{tree}", "-p", "HEAD", "-m", "work of an earlier run")
    _git(repo, "branch", BRANCH, earlier)
    _pid_file, patch = hanging_add
    with pytest.raises(subprocess.TimeoutExpired):
        kbw._ensure_git_worktree(repo, target, BRANCH)
    patch.undo()

    kbw._ensure_git_worktree(repo, target, BRANCH)

    assert _git(target, "rev-parse", "HEAD") == earlier
    _assert_finished(target)


def test_half_made_tree_on_disk_is_rebuilt(repo, target):
    """The dispatcher died during the add, so nothing cleaned up after it."""
    kbw._ensure_git_worktree(repo, target, BRANCH)
    _make_half_made(target)

    kbw._ensure_git_worktree(repo, target, BRANCH)

    _assert_finished(target)


@pytest.fixture
def make_task(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()

    def _make(workspace: Path):
        with kbc.connect() as conn:
            task_id = kb.create_task(
                conn, title="t", workspace_kind="worktree", workspace_path=str(workspace), branch_name=BRANCH)
            return kb.get_task(conn, task_id)

    return _make


def test_half_made_requested_path_is_rebuilt_in_place(repo, target, make_task):
    kbw._ensure_git_worktree(repo, target, BRANCH)
    _make_half_made(target)

    path, branch = kbw._resolve_worktree_workspace(make_task(target))

    assert (path, branch) == (target, BRANCH)
    _assert_finished(target)


@pytest.mark.parametrize("locked", [False, True])
def test_finished_tree_with_uncommitted_work_is_reused(repo, target, make_task, locked):
    kbw._ensure_git_worktree(repo, target, BRANCH)
    (target / "a.txt").write_text("edited\n", encoding="utf-8")
    (target / "new.txt").write_text("new\n", encoding="utf-8")
    if locked:
        _git(repo, "worktree", "lock", str(target))

    kbw._ensure_git_worktree(repo, target, BRANCH)
    kbw._resolve_worktree_workspace(make_task(target))

    assert (target / "a.txt").read_text(encoding="utf-8") == "edited\n"
    assert (target / "new.txt").read_text(encoding="utf-8") == "new\n"
    assert (_admin(target) / "locked").exists() is locked


def test_failed_add_leaves_files_that_were_there_before(repo, target):
    target.mkdir(parents=True)
    (target / "notes.txt").write_text("mine\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="git worktree add failed"):
        kbw._ensure_git_worktree(repo, target, BRANCH)

    assert (target / "notes.txt").read_text(encoding="utf-8") == "mine\n"


def test_refused_add_keeps_a_locked_worktree_whose_disk_is_away(repo, target, tmp_path):
    kbw._ensure_git_worktree(repo, target, BRANCH)
    (target / "a.txt").write_text("staged\n", encoding="utf-8")
    _git(target, "add", "a.txt")
    _git(repo, "worktree", "lock", str(target))
    target.rename(tmp_path / "unmounted")

    with pytest.raises(RuntimeError, match="git worktree add failed"):
        kbw._ensure_git_worktree(repo, target, BRANCH)

    (tmp_path / "unmounted").rename(target)
    assert _git(target, "diff", "--cached", "--name-only") == "a.txt"


@pytest.mark.platforms("posix")
def test_add_checks_out_in_parallel_with_a_generous_budget(repo, target, tmp_path, monkeypatch):
    log = tmp_path / "argv"
    _wrap_git(tmp_path, monkeypatch, f'echo "$*" > {shlex.quote(str(log))}\nexec "$real" "$@"')

    kbw._ensure_git_worktree(repo, target, BRANCH)

    assert "-c checkout.workers=8" in log.read_text(encoding="utf-8")
    assert kbw._WORKTREE_ADD_TIMEOUT >= 120
    _assert_finished(target)
