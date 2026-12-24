"""``.worktreeexclude``: a Kanban card worktree leaves out the tracked directories listed there.

A repo that tracks gigabytes of data next to its code made every card check all of it out. Real git
on small repos; a ``git`` wrapper first on PATH breaks one step of the build.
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
from hermes_cli.kanban_db_context import _ctx_header
from hermes_cli.worktree_retention import hidden_index_edits

BRANCH = "wt/t_x"
FILES = ("a.txt", "data/big.bin", "data/sub/deep.bin", "database/schema.sql", "src/data/code.py")
EXCLUDED = {"data/big.bin", "data/sub/deep.bin"}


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
    for name in FILES:
        (path / name).parent.mkdir(parents=True, exist_ok=True)
        (path / name).write_text(f"{name}\n", encoding="utf-8")
    _git(path, "add", ".")
    _git(path, "commit", "-m", "init")
    return path


@pytest.fixture
def target(repo) -> Path:
    return repo / ".worktrees" / "t_x"


def _exclude(repo: Path, text: str = "data\n") -> None:
    """Untracked on purpose: the list is read from the main checkout, not from the commit."""
    (repo / ".worktreeexclude").write_text(text, encoding="utf-8")


def _on_disk(tree: Path) -> set[str]:
    return {
        p.relative_to(tree).as_posix() for p in tree.rglob("*")
        if p.is_file() and p.relative_to(tree).parts[0] not in (".git", ".worktrees", ".worktreeexclude")
    }


def _is_locked(tree: Path) -> bool:
    return (Path(_git(tree, "rev-parse", "--absolute-git-dir")) / "locked").exists()


def test_listed_directory_is_left_out_and_the_tree_is_clean(repo, target):
    _exclude(repo, "\ufeff# project data\n\ndata/\n")

    kbw._ensure_git_worktree(repo, target, BRANCH)

    # Only the top-level ``data``: ``src/data`` and ``database`` are other directories.
    assert _on_disk(target) == set(FILES) - EXCLUDED
    assert _git(target, "status", "--porcelain") == ""
    assert _git(target, "branch", "--show-current") == BRANCH
    assert not _is_locked(target)


def test_nested_directory_can_be_left_out(repo, target):
    _exclude(repo, "data/sub\nsrc/data\n")

    kbw._ensure_git_worktree(repo, target, BRANCH)

    assert _on_disk(target) == {"a.txt", "data/big.bin", "database/schema.sql"}


def test_commit_from_a_sparse_tree_keeps_the_left_out_files(repo, target):
    _exclude(repo)
    kbw._ensure_git_worktree(repo, target, BRANCH)
    (target / "a.txt").write_text("edited\n", encoding="utf-8")

    _git(target, "commit", "-am", "work")

    assert set(_git(target, "ls-tree", "-r", "--name-only", "HEAD").splitlines()) == set(FILES)
    assert _git(target, "diff", "--name-only", "main", "HEAD") == "a.txt"


def test_sparse_checkout_add_brings_the_directory_back(repo, target):
    _exclude(repo, "data\nsrc\n")
    kbw._ensure_git_worktree(repo, target, BRANCH)
    assert kbw.sparse_excluded_dirs(target) == ["data", "src"]

    _git(target, "sparse-checkout", "add", "/data/")

    assert _on_disk(target) == set(FILES) - {"src/data/code.py"}
    assert kbw.sparse_excluded_dirs(target) == ["src"]


@pytest.mark.parametrize("text", [
    None, "", "# only\n\n# comments\n", "/abs\n../x\ndata/../src\n*\n!data\ndat?\n[d]ata\ndata\\sub\n.\n",
])
def test_no_valid_entry_means_a_full_checkout(repo, target, text):
    if text is not None:
        _exclude(repo, text)

    kbw._ensure_git_worktree(repo, target, BRANCH)

    assert _on_disk(target) == set(FILES)
    assert kbw.sparse_excluded_dirs(target) == []


def test_invalid_entry_does_not_disable_the_valid_ones(repo, target, caplog):
    _exclude(repo, "/abs\ndata\n")

    kbw._ensure_git_worktree(repo, target, BRANCH)

    assert _on_disk(target) == set(FILES) - EXCLUDED
    assert "/abs" in caplog.text


def test_existing_branch_gets_a_full_checkout(repo, target):
    """It may hold commits in a left-out directory."""
    _exclude(repo)
    _git(repo, "branch", BRANCH)

    kbw._ensure_git_worktree(repo, target, BRANCH)

    assert _on_disk(target) == set(FILES)


def test_main_checkout_stays_full(repo, target):
    _exclude(repo)

    kbw._ensure_git_worktree(repo, target, BRANCH)

    assert _on_disk(repo) == set(FILES)
    config = subprocess.run(["git", "-C", str(repo), "config", "core.sparseCheckout"],
                            capture_output=True, check=False)
    assert config.returncode == 1  # not set
    assert _git(repo, "status", "--porcelain") == "?? .worktreeexclude"


@pytest.mark.platforms("posix")
@pytest.mark.parametrize(("step", "ending", "error"), [
    ("sparse-checkout set", "exit 1", RuntimeError),
    ("sparse-checkout set", "sleep 30", subprocess.TimeoutExpired),
    ("read-tree", "exit 1", RuntimeError),
    ("read-tree", "sleep 30", subprocess.TimeoutExpired),
    ("worktree unlock", "exit 1", RuntimeError),
])
def test_broken_build_is_removed_and_the_retry_succeeds(repo, target, tmp_path, monkeypatch, step, ending, error):
    _exclude(repo)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = bin_dir / "git"
    script.write_text(
        f'#!/bin/sh\ncase " $* " in\n*" -C {target} "*"{step} "*) echo x > {shlex.quote(str(target))}/partial; {ending} ;;\n'
        f'*) exec {shlex.quote(shutil.which("git") or "git")} "$@" ;;\nesac\n',
        encoding="utf-8",
    )
    script.chmod(0o755)
    with monkeypatch.context() as patch:
        patch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
        patch.setattr(kbw, "_WORKTREE_ADD_TIMEOUT", 3)
        with pytest.raises(error):
            kbw._ensure_git_worktree(repo, target, BRANCH)

    assert not target.exists()
    assert _git(repo, "rev-parse", BRANCH) == _git(repo, "rev-parse", "main")
    kbw._ensure_git_worktree(repo, target, BRANCH)
    assert _git(target, "status", "--porcelain") == ""
    assert _git(target, "branch", "--show-current") == BRANCH
    assert not _is_locked(target)


def test_build_killed_before_the_checkout_counts_as_half_made(repo, target):
    """The dispatcher died between the steps, so nothing cleaned up after it."""
    _git(repo, "worktree", "add", "--no-checkout", "--lock", "-b", BRANCH, str(target), "HEAD")
    subprocess.run(["git", "-C", str(target), "sparse-checkout", "set", "--no-cone", "--stdin"],
                   input="/*\n!/data/\n", text=True, check=True, capture_output=True)

    assert kbw._is_half_made_worktree(target)


def test_file_written_over_a_left_out_path_counts_as_an_edit(repo, target):
    """``git status`` hides it, so cleanup relies on this check to keep the tree."""
    _exclude(repo)
    kbw._ensure_git_worktree(repo, target, BRANCH)
    assert hidden_index_edits(target) == []

    (target / "data").mkdir()
    (target / "data" / "big.bin").write_text("new\n", encoding="utf-8")

    assert hidden_index_edits(target) == ["data/big.bin"]


@pytest.fixture
def header(tmp_path, monkeypatch):
    """Render the card header of a task in the given workspace."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()

    def _render(kind: str, workspace: Path) -> list[str]:
        lines: list[str] = []
        with kbc.connect() as conn:
            task_id = kb.create_task(conn, title="t", workspace_kind=kind, workspace_path=str(workspace))
            task = kb.get_task(conn, task_id)
            assert task is not None
            _ctx_header(lines, task, conn)
        return lines

    return _render


def test_header_names_the_left_out_directories(repo, target, header):
    _exclude(repo)
    kbw._ensure_git_worktree(repo, target, BRANCH)

    lines = header("worktree", target)

    workspace = next(i for i, line in enumerate(lines) if line.startswith("Workspace:"))
    note = lines[workspace + 1]
    assert "`data`" in note
    assert str(repo) in note
    assert "git sparse-checkout add" in note


def test_header_has_no_sparse_line_without_a_sparse_worktree(repo, target, header):
    kbw._ensure_git_worktree(repo, target, BRANCH)
    sparse = target.with_name("t_sparse")
    _exclude(repo)
    kbw._ensure_git_worktree(repo, sparse, "wt/t_sparse")

    for kind, workspace in (
        ("worktree", target), ("worktree", target.with_name("missing")), ("worktree", repo), ("scratch", sparse),
    ):
        assert "sparse-checkout" not in "\n".join(header(kind, workspace)), (kind, workspace)


def test_unreadable_patterns_do_not_break_the_header(repo, target, header):
    _exclude(repo)
    kbw._ensure_git_worktree(repo, target, BRANCH)
    admin = Path(_git(target, "rev-parse", "--absolute-git-dir"))
    (admin / "info" / "sparse-checkout").unlink()

    assert "sparse-checkout" not in "\n".join(header("worktree", target))
