"""A sandboxed worker cannot read the copies of the Hermes home: the home repo, its worktrees, checkpoints, backups."""
import subprocess

import pytest

from hermes_cli import kanban_sandbox as kbs
from tests.hermes_cli import test_kanban_sandbox as base
from tests.hermes_cli import test_kanban_sandbox_control_paths as control
from tests.hermes_cli.test_kanban_sandbox import _fake_host, needs_bwrap
from tests.hermes_cli.test_kanban_sandbox_control_paths import _git
from tests.hermes_cli.test_kanban_sandbox_workspace import _build, _commit_steps, _repo, _work

pytestmark = pytest.mark.platforms("linux")
sandbox_base_dir = base.bwrap_host_dir  # shared fixtures: a base dir outside the masked /tmp,
board_host = control.host               # and a host with the board moved and not moved

MARKER = "live-wallet-key"
# Answers one JSON list of [verb, path, ...] steps: folder entries, file text, or [exit code, stdout].
_READER = """
import json, os, subprocess, sys
def do(verb, *p):
    try:
        if verb == "list":
            return sorted(os.listdir(p[0]))
        if verb == "read":
            return open(p[0]).read()
        if verb == "write":
            open(p[0], "a").close()
            return "ok"
        r = subprocess.run(p, capture_output=True, text=True)
        return [r.returncode, r.stdout]
    except OSError as exc:
        return str(exc.strerror)
print(json.dumps([do(*step) for step in json.loads(sys.stdin.readline())]))
"""


@pytest.fixture
def host(board_host):
    """``board_host`` with a marker committed in the home repo, checked out in a worktree of it, and copied into
    ``checkpoints`` and ``backups`` of the root and of both profiles."""
    root = board_host.root
    (root / "wallet").write_text(MARKER)
    _git(root, "add", "-f", "wallet")
    _git(root, "commit", "-q", "-m", "backup")
    _git(root, "worktree", "add", "-q", str(root / ".worktrees" / "x"), "-b", "x")
    for home in (root, root / "profiles" / "mine", root / "profiles" / "other"):
        for name in ("checkpoints", "backups"):
            (home / name).mkdir()
            (home / name / "copy").write_text(MARKER)
    return board_host


def _show(folder, ref="HEAD:wallet"):
    return ["run", "git", "-C", str(folder), "show", ref]


@needs_bwrap
def test_every_copy_is_empty_and_refuses_a_write(host):
    root = host.root
    folders = [root / name for name in (".git", ".worktrees", "checkpoints", "backups")]
    folders += [root / "profiles" / "mine" / name for name in ("checkpoints", "backups")]
    foreign = [root / "profiles" / "other" / name for name in ("checkpoints", "backups")]
    assert all(any(folder.iterdir()) for folder in (*folders, *foreign))
    got, _warning = _work(host, host.ws, [[verb, str(d / sub)] for ds in (folders, foreign)
                                          for verb, sub in (("list", ""), ("write", "f")) for d in ds], worker=_READER)
    own, other = got[:2 * len(folders)], got[2 * len(folders):]
    assert own == [[]] * len(folders) + ["Read-only file system"] * len(folders)
    # Hiding all of another profile is as good as hiding these two folders of it.
    gone = "No such file or directory"
    assert all(r in ([], gone) for r in other[:2]) and all(r in ("Read-only file system", gone) for r in other[2:]), other


@needs_bwrap
def test_git_in_the_home_repo_cannot_show_the_marker(host):
    steps = [_show(host.root), _show(host.root / ".worktrees" / "x"),
             ["run", "git", f"--git-dir={host.root / '.git'}", "show", "HEAD:wallet"]]
    on_the_host = subprocess.run(steps[0][1:], capture_output=True, text=True, check=True)
    assert on_the_host.stdout == MARKER
    got, _warning = _work(host, host.ws, steps, worker=_READER)
    assert all(rc != 0 and out == "" for rc, out in got), got


@needs_bwrap
def test_git_in_hermes_agent_and_its_worktrees_still_works(host):
    agent = _repo(host.root / "hermes-agent")
    ws = agent / ".worktrees" / "t_1"
    _git(agent, "worktree", "add", "-q", str(ws), "-b", "t_1")
    got, warning = _work(host, ws, [["run", "git", "-C", str(agent), "rev-parse", "HEAD"], *_commit_steps(ws)])
    assert got == ["ok"] * 4 and "git dir" not in warning


@needs_bwrap
def test_a_scratch_workspace_that_names_the_home_repo_starts_with_a_warning_and_reads_nothing(host):
    git_file = host.ws / ".git"
    git_file.write_text(f"gitdir: {host.root / '.git' / 'worktrees' / 'x'}\n")
    (own, (rc, out)), warning = _work(host, host.ws, [["write", str(host.ws / "f")], _show(host.ws, "x:wallet")],
                                      worker=_READER)
    assert own == "ok" and rc != 0 and out == ""
    assert str(host.root / ".git") in warning and "git does not work there" in warning


@needs_bwrap
def test_folders_of_the_same_name_elsewhere_stay_visible(host):
    files = [parent / name / "f" for parent in (host.ws, host.root / "data") for name in ("backups", "checkpoints")]
    for path in files:
        path.parent.mkdir()
        path.write_text("mine")
    got, _warning = _work(host, host.ws, [["read", str(p)] for p in files] + [["write", str(p)] for p in files],
                          worker=_READER)
    assert got == ["mine"] * 4 + ["ok"] * 4


@pytest.mark.parametrize("exists", [True, False])
@pytest.mark.parametrize("name", [".git", ".worktrees", ".worktrees/x", "checkpoints", "backups"])
def test_a_tenant_cannot_list_a_copy(tmp_path, name, exists):
    host = _fake_host(tmp_path)
    folder = host.root / name
    if exists:
        folder.mkdir(parents=True)
    for grant in ({"listed": [folder]}, {"rw_paths": [str(folder)]}):
        with pytest.raises(kbs.SandboxUnavailable, match="overlaps the masked path"):
            _build(host, host.ws, bwrap="/usr/bin/bwrap", **grant)


def test_the_selftest_probe_reports_a_readable_home_repo(tmp_path):
    for name in ("home", "agent"):
        _repo(tmp_path / name)
    (tmp_path / "none").mkdir()

    def oks(hidden, visible):
        return [r["ok"] for r in kbs._probe_repos(str(tmp_path / hidden), str(tmp_path / visible))]

    assert oks("home", "agent") == [False, True]
    assert oks("none", "none") == [True, False]
