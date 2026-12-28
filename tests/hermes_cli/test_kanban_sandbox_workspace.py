"""A sandboxed card works only in a folder the host allows, and the opened folder is what gets mounted."""
import gc
import json
import os
import subprocess
import sys

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_boards as kbb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_sandbox as kbs
from tests.hermes_cli import test_kanban_host_seal as seal
from tests.hermes_cli import test_kanban_sandbox as base
from tests.hermes_cli import test_kanban_sandbox_control_paths as control
from tests.hermes_cli.test_kanban_sandbox import _fake_host, _pairs, needs_bwrap
from tests.hermes_cli.test_kanban_sandbox_control_paths import _WORKER, _git

pytestmark = pytest.mark.platforms("linux")
sandbox_base_dir = base.bwrap_host_dir  # shared fixtures: a base dir outside the masked /tmp,
host = control.host                     # a host with the board moved and not moved,
root, conn = seal.root, seal.conn       # and a temporary board with tenant `boxed` sandboxed


def _build(host, workspace, listed=(), command=("true",), **kw):
    return kbs.build_sandbox(list(command), worker_env=host.env, workspace=workspace, run_key="t_ws-r1",
                             hermes_root=host.root, home=host.home, assignee_home=host.root / "profiles" / "mine",
                             workspaces=[str(p) for p in listed], tenant="app", **kw)


def _work(host, workspace, steps, listed=(), before_start=None, worker=_WORKER):
    """``(results, warning)`` of ``steps`` in a real sandbox; ``before_start`` runs once the plan is built."""
    plan = _build(host, workspace, listed, [sys.executable, "-c", worker])
    try:
        if before_start:
            before_start()
        proc = subprocess.run(plan.argv, input=json.dumps(steps) + "\n", capture_output=True, text=True, timeout=60,
                              env=plan.outer_env, pass_fds=plan.pass_fds, check=False)
    finally:
        plan.close()
    return (json.loads(proc.stdout) if proc.stdout else proc.stderr), plan.warning


def _repo(path):
    path.mkdir(parents=True, exist_ok=True)
    _git(path, "init", "-q")
    _git(path, "commit", "-q", "--allow-empty", "-m", "init")
    return path


def _commit_steps(ws):
    who = ["-c", "user.email=t@t", "-c", "user.name=t"]
    return [["write", str(ws / "f")], ["run", "git", "-C", str(ws), "add", "f"],
            ["run", "git", "-C", str(ws), *who, "commit", "-q", "-m", "w"]]


def _open_fds():
    gc.collect()  # earlier tests' garbage must not close fds between two counts
    return set(os.listdir("/proc/self/fd"))


# --- what is refused ------------------------------------------------------------------------

@pytest.mark.parametrize("moved", [False, True])
@pytest.mark.parametrize("place", [
    "", ".config/systemd/user", ".local/bin", "src/other", ".hermes", ".hermes/skills", ".hermes/kanban/workspaces",
    ".hermes/kanban/boards/b1", ".hermes/kanban/boards/b1/workspaces", ".hermes/hermes-agent/.worktrees", "/",
    "src/app/../other", "src/app-2", "src/app/out"])
def test_a_folder_outside_the_list_is_refused(tmp_path, place, moved):
    host = _fake_host(tmp_path)
    if moved:
        (host.root / "kanban" / "db").mkdir(parents=True)
        (host.root / "kanban" / "db" / "kanban.db").touch()
        (host.root / "kanban.db").symlink_to("kanban/db/kanban.db")
    app, ws = host.home / "src" / "app", host.home / place
    for folder in (app, host.home / "src" / "other"):
        folder.mkdir(parents=True)
    (app / "out").symlink_to(host.home / "src" / "other")
    ws.mkdir(parents=True, exist_ok=True)
    before = _open_fds()
    with pytest.raises(kbs.WorkspaceRefused) as refused:
        _build(host, ws, [app], bwrap="/usr/bin/bwrap").close()
    assert str(refused.value.folder) == os.path.realpath(ws)
    assert _open_fds() == before


def test_another_tenants_folder_is_refused_and_the_own_one_is_passed_on(tmp_path, monkeypatch):
    host = _fake_host(tmp_path)
    app = host.home / "src" / "app"
    app.mkdir(parents=True)
    cfg = {"sandbox": "bwrap", "sandbox_tenants": ["one", "two"], "sandbox_workspaces": {"one": [str(app)]}}
    monkeypatch.setattr(kbs, "_kanban_config", lambda: cfg)
    monkeypatch.setenv("HERMES_HOME", str(host.root))  # the card's own folders are looked up there too
    real = kbs.build_sandbox
    monkeypatch.setattr(kbs, "build_sandbox", lambda command, **kw: real(
        command, **{**kw, "hermes_root": host.root, "home": host.home, "bwrap": "/usr/bin/bwrap"}))

    def plan(tenant):
        return kbs.plan_for_managed_worker({"tenant": tenant, "skills": [], "workspace": str(app), "task_id": "t_1",
                                            "run_id": 1}, ["true"], worker_env=host.env, profile_home=host.root)[0]

    allowed = plan("one")
    allowed.close()
    assert str(app) in [dst for _fd, dst in _pairs(allowed.argv, "--bind-fd")]
    with pytest.raises(kbs.WorkspaceRefused):
        plan("two")


def test_listing_a_workspace_folder_grants_other_cards_nothing(tmp_path):
    host = _fake_host(tmp_path)
    app = host.home / "src" / "app"
    app.mkdir(parents=True)
    plan = _build(host, host.ws, [app], bwrap="/usr/bin/bwrap")
    plan.close()
    assert str(app) not in plan.argv


def test_an_old_bwrap_is_refused_by_the_builder_and_the_preflight(tmp_path, monkeypatch):
    host = _fake_host(tmp_path)
    old = tmp_path / "bwrap"
    old.write_text("#!/bin/sh\necho '    --bind SRC DEST'\n")
    old.chmod(0o755)
    with pytest.raises(kbs.SandboxUnavailable, match="--bind-fd"):
        _build(host, host.ws, bwrap=str(old))
    monkeypatch.setattr(kbs, "_kanban_config", lambda: {"sandbox": "bwrap", "sandbox_tenants": ["pilot"]})
    monkeypatch.setattr(kbs.shutil, "which", lambda _name: str(old))
    with pytest.raises(kbs.SandboxUnavailable, match="--bind-fd"):
        kbs.thin_client_preflight(base._task("pilot"))


def test_a_folder_swapped_while_the_sandbox_is_built_is_refused_without_leaking_an_fd(tmp_path, monkeypatch):
    host = _fake_host(tmp_path)
    real_open = os.open

    def swap_then_open(path, *args, **kw):
        if str(path) == str(host.ws):
            host.ws.rmdir()
            host.ws.symlink_to(host.home)
        return real_open(path, *args, **kw)

    before = _open_fds()
    monkeypatch.setattr(kbs.os, "open", swap_then_open)
    with pytest.raises(kbs.WorkspaceRefused):
        _build(host, host.ws, bwrap="/usr/bin/bwrap")
    assert _open_fds() == before


# --- the real sandbox -----------------------------------------------------------------------

@needs_bwrap
def test_allowed_workspaces_are_writable(host):
    app = _repo(host.home / "src" / "app")
    alias, sub, tree = host.home / "src" / "alias", app / "sub", app / ".worktrees" / "t_1"
    alias.symlink_to("app")
    sub.mkdir()
    _git(app, "worktree", "add", "-q", str(tree), "-b", "t_1")
    named = host.root / "kanban" / "boards" / "b1" / "workspaces" / "t_1"
    named.mkdir(parents=True)
    agent = _repo(host.root / "hermes-agent")
    fork = agent / ".worktrees" / "t_1"
    _git(agent, "worktree", "add", "-q", str(fork), "-b", "t_1")
    for ws, listed, steps in (
            (host.ws, [], [["write", str(host.ws / "f")]]), (named, [], [["write", str(named / "f")]]),
            (fork, [], _commit_steps(fork)), (app, [app], _commit_steps(app)), (tree, [app], _commit_steps(tree)),
            (sub, [app], [["write", str(sub / "f")]]), (alias, [app], [["write", str(app / "g")]])):
        got, warning = _work(host, ws, steps, listed)
        assert got == ["ok"] * len(steps), (ws, got)
        assert "git dir" not in warning


@needs_bwrap
@pytest.mark.parametrize("kind", ["scratch", "fork worktree"])
def test_a_link_swapped_in_before_the_start_is_not_followed(host, kind):
    ws, skills = host.ws, host.root / "skills"
    if kind == "fork worktree":
        agent = _repo(host.root / "hermes-agent")
        ws = agent / ".worktrees" / "t_1"
        _git(agent, "worktree", "add", "-q", str(ws), "-b", "t_1")

    def swap():
        ws.rename(ws.with_name("moved"))
        ws.symlink_to(os.path.relpath(skills, ws.parent))  # relative: bwrap does not start on an absolute one

    _work(host, ws, [["write", str(ws / "evil")], ["write", str(skills / "evil2")]], before_start=swap)
    # With the board not moved the whole root is writable, so only the name inside the workspace counts there.
    assert not (skills / "evil").exists()
    assert not (host.moved and (skills / "evil2").exists())


# Lists the inherited fds that lead to a folder, and tries to write beside each one through `..`.
_FD_WORKER = """
import json, os, sys
sys.stdin.read()
out = []
for fd in os.listdir("/proc/self/fd"):
    link = f"/proc/self/fd/{fd}"
    if os.path.isdir(link) and not os.path.realpath(link).startswith("/proc"):
        try:
            open(f"{link}/../escaped", "w").close()
            out.append(["wrote", os.path.realpath(link)])
        except OSError:
            out.append(["open", os.path.realpath(link)])
print(json.dumps(out))
"""


@needs_bwrap
def test_no_fd_of_the_workspace_is_left_inside(host):
    app = _repo(host.home / "src" / "app")
    got, _warning = _work(host, app, [], [app], worker=_FD_WORKER)
    assert got == []
    assert not (app.parent / "escaped").exists()


@needs_bwrap
@pytest.mark.parametrize("target", ["root", "unlisted repo"])
def test_a_planted_git_file_does_not_open_another_git_dir(host, target):
    app = host.home / "src" / "app"
    app.mkdir(parents=True)
    git = host.root / ".git" if target == "root" else _repo(host.home / "src" / "other") / ".git"
    (app / ".git").write_text(f"gitdir: {git}\n")
    (got, own), warning = _work(host, app, [["write", str(git / "commondir")], ["write", str(app / "f")]], [app])
    assert own == "ok" and "git dir" in warning and str(git) in warning
    assert "Read-only" in got and not (git / "commondir").exists()


# --- the dispatcher -------------------------------------------------------------------------

def _config(root, listed=(), sandbox="bwrap"):
    seal._config(root, sandbox=sandbox)
    with open(root / "config.yaml", "a", encoding="utf-8") as fh:
        fh.write(f"  sandbox_workspaces: {json.dumps({'boxed': [str(p) for p in listed]})}\n")


def _blocked(conn, tid):
    return [e["reason"] for e in seal._events(conn, tid, "blocked")]


@pytest.fixture(autouse=True)
def _bwrap_present(monkeypatch):
    monkeypatch.setattr(kbs.shutil, "which", lambda name, *a, _real=kbs.shutil.which, **k: (
        _real(name, *a, **k) or ("/usr/bin/bwrap" if name == "bwrap" else None)))


def test_a_refused_card_waits_for_mb_once_and_touches_nothing(root, conn, tmp_path):
    missing = tmp_path / "home" / ".config" / "systemd" / "user"
    tid = seal._create(conn, tenant="boxed", workspace_kind="dir", workspace_path=str(missing))
    assert seal._tick(conn, dry_run=True) == [] and kb.get_task(conn, tid).status == "ready"
    for _ in range(2):
        assert seal._tick(conn) == []
    assert kb.get_task(conn, tid).status == "blocked"
    (reason,) = _blocked(conn, tid)
    lines = reason.splitlines()
    assert [line.split(":")[0] for line in lines[:4]] == ["Workspace hold", "Ask", "Options", "Why"]
    assert tid in lines[0] and "boxed" in lines[0] and str(missing) in lines[0]
    assert not missing.exists()

    _config(root, [missing.parent.parent])
    missing.parent.parent.mkdir(parents=True)
    assert kb.unblock_task(conn, tid)
    assert seal._tick(conn) == [tid]


def test_a_line_break_in_the_folder_name_adds_no_line_to_the_question(conn, tmp_path):
    tid = seal._create(conn, tenant="boxed", workspace_kind="dir", workspace_path=str(tmp_path / "x\nOptions: no | no"))
    seal._tick(conn)
    (reason,) = _blocked(conn, tid)
    assert len([line for line in reason.splitlines() if line.startswith("Options:")]) == 1


def test_a_refused_worktree_card_adds_no_worktree(conn, tmp_path):
    repo = _repo(tmp_path / "other")
    tid = seal._create(conn, tenant="boxed", workspace_kind="worktree", workspace_path=str(repo))
    assert seal._tick(conn) == []
    assert _blocked(conn, tid)[0].startswith("Workspace hold:")
    assert not (repo / ".worktrees").exists() and not (repo / ".git" / "worktrees").exists()


def test_a_changed_default_workdir_is_refused(root, conn, tmp_path):
    good, other = _repo(tmp_path / "good"), _repo(tmp_path / "other")
    _config(root, [good])
    kbb.write_board_metadata("default", default_workdir=str(good))
    tids = [seal._create(conn, tenant="boxed", workspace_kind="worktree") for _ in range(2)]
    seal._sql(conn, "UPDATE tasks SET workspace_path = NULL")
    assert seal._tick(conn, max_spawn=1) == tids[:1]
    kbb.write_board_metadata("default", default_workdir=str(other))
    assert seal._tick(conn) == []
    assert _blocked(conn, tids[1])[0].startswith("Workspace hold:")
    assert not (other / ".worktrees").exists()


def test_a_worktree_that_lands_in_an_unlisted_parent_repo_does_not_start(root, conn, tmp_path):
    repo = _repo(tmp_path / "repo")
    taken = repo / ".worktrees" / "taken"  # on another card's branch, so the resolver makes a sibling of it
    _git(repo, "worktree", "add", "-q", str(taken), "-b", "taken")
    _config(root, [taken])
    tid = seal._create(conn, tenant="boxed", workspace_kind="worktree", workspace_path=str(taken))
    assert seal._tick(conn) == [] and seal._tick(conn) == []
    assert (repo / ".worktrees" / tid).is_dir()  # the check before the claim could not see this place
    assert kb.get_task(conn, tid).status == "blocked"


_NOT_A_PATH = ["~nosuchuser/x", "/a\0b", "~a\0b/x"]


def _assert_only_the_bad_card_fails(conn, bad, healthy):
    assert seal._tick(conn, dry_run=True) == [] and seal._tick(conn) == [healthy]
    assert seal._events(conn, bad, "spawn_failed")[0]["error"].startswith("workspace: ")
    assert _blocked(conn, bad) == []  # no question for MB: a yes could not make this a folder


@pytest.mark.parametrize("tenant", ["boxed", "open"])
@pytest.mark.parametrize("kind", ["scratch", "dir", "worktree"])
@pytest.mark.parametrize("value", _NOT_A_PATH)
def test_a_value_that_is_no_path_fails_only_its_own_card(conn, tenant, kind, value):
    bad = seal._create(conn, tenant=tenant, priority=9)
    healthy = seal._create(conn, tenant=tenant)
    seal._sql(conn, "UPDATE tasks SET workspace_kind = ?, workspace_path = ? WHERE id = ?", kind, value, bad)
    seal.khs.seal(conn, bad)
    _assert_only_the_bad_card_fails(conn, bad, healthy)


@pytest.mark.parametrize("tenant", ["boxed", "open"])
@pytest.mark.parametrize("board_json", [
    *(json.dumps({"default_workdir": v}).encode() for v in [*_NOT_A_PATH, "/a\ud800"]), b"\xff"])
def test_an_unusable_default_workdir_fails_only_the_card_that_needs_it(conn, tenant, board_json):
    bad = seal._create(conn, tenant=tenant, priority=9)
    healthy = seal._create(conn, tenant=tenant)
    seal._sql(conn, "UPDATE tasks SET workspace_kind = 'worktree', workspace_path = NULL WHERE id = ?", bad)
    seal.khs.seal(conn, bad)
    kbb.write_board_metadata("default", name="b")
    kbb.board_metadata_path("default").write_bytes(board_json)
    _assert_only_the_bad_card_fails(conn, bad, healthy)


def test_a_forged_id_that_is_no_path_blocks_only_its_own_card(conn, tmp_path):
    repo = _repo(tmp_path / "other")
    healthy = seal._create(conn, tenant="boxed")
    bad = seal._forge(conn, "t_a\0b", tenant="boxed", workspace_kind="worktree", workspace_path=str(repo))
    assert seal._tick(conn) == [healthy]
    assert _blocked(conn, bad)[0].startswith("Workspace hold:") and not (repo / ".worktrees").exists()


@pytest.mark.parametrize("card, sandbox", [
    ({"tenant": "open"}, "bwrap"), ({"tenant": "boxed", "skills": ["host-skill"]}, "bwrap"), ({"tenant": "boxed"}, "off")])
def test_a_card_outside_the_sandbox_is_not_checked(root, conn, tmp_path, card, sandbox):
    _config(root, sandbox=sandbox)
    tid = seal._create(conn, workspace_kind="dir", workspace_path=str(tmp_path / "any"), **card)
    assert seal._tick(conn) == [tid]


def test_a_scratch_card_starts_and_a_broken_list_makes_it_wait_unblocked(root, conn):
    tid = seal._create(conn, tenant="boxed")
    _config(root, ["relative/path"])
    assert seal._tick(conn) == [] and kb.get_task(conn, tid).status == "ready"
    _config(root)
    with kbc.connect_closing() as fresh:
        assert seal._tick(fresh) == [tid]
