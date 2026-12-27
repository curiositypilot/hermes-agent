"""A sandboxed worker cannot read the copies of the Hermes home: the home repo, its worktrees, checkpoints, backups."""
import subprocess
import sys
from pathlib import Path

import pytest

from hermes_cli import kanban_sandbox as kbs
from hermes_cli.config import _HERMES_HOME_SUBDIRS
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
    for home in (root, root / "profiles" / "mine"):  # backups then holds only its private, empty config folder
        (home / "backups" / "config").mkdir()
    folders = [root / name for name in (".git", ".worktrees", "checkpoints", "backups")]
    folders += [root / "profiles" / "mine" / name for name in ("checkpoints", "backups")]
    foreign = [root / "profiles" / "other" / name for name in ("checkpoints", "backups")]
    assert all(any(folder.iterdir()) for folder in (*folders, *foreign))
    got, _warning = _work(host, host.ws, [[verb, str(d / sub)] for ds in (folders, foreign)
                                          for verb, sub in (("list", ""), ("write", "f")) for d in ds], worker=_READER)
    own, other = got[:2 * len(folders)], got[2 * len(folders):]
    listed = [["config"] if d.name == "backups" else [] for d in folders]
    assert own == listed + ["Read-only file system"] * len(folders)
    # Hiding all of another profile is as good as hiding these two folders of it.
    gone = "No such file or directory"
    assert all(r in ([], gone) for r in other[:2]) and all(r in ("Read-only file system", gone) for r in other[2:]), other


def _config_host(host, home, text, good="model: good-model\n"):
    """``home/config.yaml`` = ``text``, with a newest good copy, an older one and other files beside them."""
    folder = home / "backups" / "config"
    folder.mkdir()
    for name in ("config.yaml.good.20260101-000000", "config.yaml.pre-setup.20270101-000000"):
        (folder / name).write_text(MARKER)
    (folder / "config.yaml.good.20990101-000000").symlink_to(host.root / "wallet")
    newest = folder / "config.yaml.good.20260202-000000"
    newest.write_text(good)
    (home / "config.yaml").write_text(text)
    for sub in _HERMES_HOME_SUBDIRS:  # a worker cannot create these in a read-only home
        (home / sub).mkdir(parents=True, exist_ok=True)
    return newest


def _load(home):
    """A step that loads ``home``'s config in a fresh process and prints the model, then any warning."""
    code = (f"import sys; sys.path.insert(0, {str(Path(kbs.__file__).parents[1])!r}); "
            "from hermes_cli.config import load_config; print(load_config()['model'], flush=True)")
    return ["run", "env", f"HERMES_HOME={home}", "sh", "-c", 'exec "$0" "$@" 2>&1', sys.executable, "-c", code]


@needs_bwrap
@pytest.mark.parametrize("name", ["", "profiles/mine"])
def test_a_broken_config_falls_back_to_the_good_copy(host, name):
    home = host.root / name
    _config_host(host, home, "model: [broken\n")
    ((rc, out),), _warning = _work(host, host.ws, [_load(home)], worker=_READER)
    assert rc == 0 and "good-model" in out.splitlines()[-1], out
    assert "running on default settings" not in out


@needs_bwrap
@pytest.mark.parametrize("edited_after_spawn", [False, True])
@pytest.mark.parametrize("name", ["", "profiles/mine"])
def test_a_valid_config_loads_without_a_backup_warning(host, name, edited_after_spawn):
    home = host.root / name
    _config_host(host, home, "model: good-model\n")

    def edit():
        if edited_after_spawn:
            (home / "config.yaml").write_text("model: new-model\n")

    ((rc, out),), _warning = _work(host, host.ws, [_load(home)], before_start=edit, worker=_READER)
    assert rc == 0 and ("new-model" if edited_after_spawn else "good-model") in out, out
    assert "Could not back up" not in out


@needs_bwrap
def test_only_the_newest_good_config_copy_of_the_own_homes_is_visible(host):
    own = [host.root, host.root / "profiles" / "mine"]
    copies = [_config_host(host, home, "model: x\n") for home in own]
    other = _config_host(host, host.root / "profiles" / "other", "model: x\n")
    steps = [[verb, str(p)] for copy in copies
             for verb, p in (("list", copy.parent.parent), ("list", copy.parent), ("read", copy), ("write", copy))]
    got, _warning = _work(host, host.ws, [*steps, ["read", str(other)]], worker=_READER)
    assert got == [["config"], [copies[0].name], "model: good-model\n", "Read-only file system"] * 2 \
        + ["No such file or directory"]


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
    files = [parent / name / "f" for parent in (host.ws, host.root / "logs") for name in ("backups", "checkpoints")]
    for path in files:
        path.parent.mkdir(parents=True)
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


def test_the_selftest_probe_allows_only_the_config_copy_in_a_hidden_folder(tmp_path):
    backups, copy = tmp_path / "backups", tmp_path / "backups" / "config" / "config.yaml.good.1"
    copy.parent.mkdir(parents=True)
    copy.write_text("model: x")
    (tmp_path / "vault").mkdir()

    def oks(config_copy=str(copy)):
        return [r["ok"] for r in kbs._probe_hidden_dirs([str(backups), str(tmp_path / "vault")], config_copy)]

    assert oks() == [True, True, True]
    assert oks(None) == [False, True]
    (copy.parent / "config.yaml.good.0").write_text("old")
    assert oks() == [False, True, True]
    copy.unlink()
    assert oks() == [False, True, False]


@needs_bwrap
def test_chat_history_and_tool_logs_are_hidden(host):
    """``state.db*``, ``sessions`` and the host logs hold keys pasted into a chat; look-alikes stay readable."""
    root, mine = host.root, host.root / "profiles" / "mine"
    dirs = [root / d for d in ("sessions", "session-index", "disk-cleanup", "telegram-bot-api")] + [mine / "sessions"]
    files = [home / name for home in (root, mine) for name in ("state.db", "state.db-wal")]
    shown = [root / "data" / "sessions" / "note", root / "data" / "state.db", host.ws / "state.db"]
    for path in (*(d / "copy" for d in dirs), *files, *shown):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(MARKER)
    steps = [["list", str(d)] for d in dirs] + [["write", str(d / "f")] for d in dirs]
    steps += [["read", str(f)] for f in (*files, *shown)]
    got, _warning = _work(host, host.ws, steps, worker=_READER)
    n = len(dirs)
    assert got[:n] == [[]] * n and got[n:2 * n] == ["Read-only file system"] * n
    assert MARKER not in got[2 * n:2 * n + len(files)]
    assert got[-len(shown):] == [MARKER] * len(shown)
