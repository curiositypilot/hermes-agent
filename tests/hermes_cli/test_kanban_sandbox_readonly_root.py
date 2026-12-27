"""Once kanban.db has moved to kanban/db, a sandboxed worker sees the hermes root read-only."""
import io
import json
import os
import subprocess
import sys

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_sandbox as kbs
from hermes_cli.config import _HERMES_HOME_SUBDIRS
from tests.hermes_cli import test_kanban_sandbox as base
from tests.hermes_cli.test_kanban_sandbox import _bwrap_fake_host, _fake_host, needs_bwrap
from tests.hermes_cli.test_kanban_sandbox_control_paths import _WORKER, _in_sandbox

pytestmark = pytest.mark.platforms("linux")
sandbox_base_dir = base.bwrap_host_dir  # the shared fixture: a base dir outside the masked /tmp

_CREATE = ("import sys; from pathlib import Path; from hermes_cli import kanban_db as kb, kanban_db_connect as kbc\n"
           "conn = kbc.connect(kb.kanban_db_path()); print(kb.create_task(conn, title=sys.argv[1])); conn.close()")


def _move_board(root):
    (root / "kanban" / "db").mkdir(parents=True)
    if (root / "kanban.db").exists():
        os.rename(root / "kanban.db", root / "kanban" / "db" / "kanban.db")
    else:
        (root / "kanban" / "db" / "kanban.db").touch()
    (root / "kanban.db").symlink_to("kanban/db/kanban.db")


def _prepare(host):
    # The host side creates this skeleton at boot; a worker's own `hermes` only checks it.
    for name in (*kbs.READONLY_PROBE_DIRS, *_HERMES_HOME_SUBDIRS):
        (host.root / name).mkdir(parents=True, exist_ok=True)
    (host.root / "SOUL.md").write_text("me\n")
    (host.root / "config.yaml").write_text("a: 1\n")
    return host


@pytest.fixture
def host(sandbox_base_dir):
    host = _prepare(_bwrap_fake_host(sandbox_base_dir))
    _move_board(host.root)
    return host


def _build(host, **kw):
    kw = {"workspace": host.ws, "assignee_home": host.root / "profiles" / "mine", **kw}
    return kbs.build_sandbox([sys.executable, "-c", _WORKER], worker_env=host.env, run_key="t_ro-r1",
                             hermes_root=host.root, home=host.home, tenant="app", **kw)


@needs_bwrap
def test_the_root_and_its_code_folders_refuse_a_new_file(host):
    root = host.root
    lock = root / "installs" / "i1" / ".install.lock"
    leases = root / "installs" / "i1" / "environments" / "e1" / ".leases"
    leases.mkdir(parents=True)
    lock.touch()
    closed = [root / "new", root / "data" / "f", *(root / d / "f" for d in kbs.READONLY_PROBE_DIRS),
              root / "installs/i1/code.py", root / "profiles/mine/state.db", root / "profiles/other/logs/f"]
    opened = [*(root / d / "f" for d in kbs.HERMES_RW_DIRS), host.ws / "f", lock, leases / "l1",
              *(root / "data" / d / "f" for d in kbs.DATA_RW_DIRS),
              *(root / "profiles/mine" / d / "f" for d in kbs.PROFILE_RW_DIRS)]
    moves = [["rename", str(root / d), str(root / f"{d}2")] for d in ("data", "kanban")]
    got_closed, got_open, got_moves = _in_sandbox(host, [["write", str(p)] for p in closed],
                                                  [["write", str(p)] for p in opened], moves)
    assert {str(p): r for p, r in zip(closed, got_closed) if "Read-only file system" not in r} == {}
    assert dict(zip(map(str, opened), got_open)) == dict.fromkeys(map(str, opened), "ok")
    assert "ok" not in got_moves


@needs_bwrap
def test_config_stays_read_only_after_the_host_replaces_it(host):
    config = host.root / "config.yaml"

    def replace():
        config.with_suffix(".tmp").write_text("a: 2\n")
        os.replace(config.with_suffix(".tmp"), config)

    before, after = _in_sandbox(host, [["write", str(config)]], [["write", str(config)]], between=replace)
    assert "Read-only" in before[0] and "Read-only" in after[0]


@needs_bwrap
@pytest.mark.parametrize("workspace", [".", ".."])
def test_a_workspace_holding_the_root_is_refused(host, workspace):
    with pytest.raises(kbs.WorkspaceRefused):
        _build(host, workspace=host.root / workspace)
    (got,) = _in_sandbox(host, [["write", str(host.root / "f")], ["write", str(host.root / "skills" / "f")]])
    assert all("Read-only" in r for r in got), got


@needs_bwrap
def test_a_tenant_folder_under_workspace_is_writable(host):
    docs = host.root / "workspace" / "projects" / "app"
    docs.mkdir(parents=True)
    plan = _build(host, rw_paths=[str(docs)])
    try:
        steps = [["write", str(docs / "f")], ["write", str(docs.parent / "f")]]
        proc = subprocess.run(plan.argv, input=json.dumps(steps) + "\n", capture_output=True, text=True,
                              env=plan.outer_env, pass_fds=plan.pass_fds, timeout=60, check=False)
    finally:
        plan.close()
    got = json.loads(proc.stdout)
    assert got[0] == "ok" and "Read-only" in got[1], proc.stderr


@needs_bwrap
@pytest.mark.parametrize("moved", [True, False])
def test_host_and_worker_share_one_board(sandbox_base_dir, monkeypatch, moved):
    host = _prepare(_bwrap_fake_host(sandbox_base_dir))
    monkeypatch.setenv("HERMES_KANBAN_DB", str(host.root / "kanban.db"))
    kbc.connect().close()
    if moved:
        _move_board(host.root)
    kbc.connect().close()  # the host's last connection is gone: the worker has to create -wal and -shm

    env = {"HERMES_KANBAN_DB": str(host.root / "kanban.db"), "HERMES_HOME": str(host.root)}
    repo = os.path.dirname(os.path.dirname(os.path.abspath(kbs.__file__)))
    run = ["run", "env", *(f"{k}={v}" for k, v in env.items()), f"PYTHONPATH={repo}", sys.executable, "-c", _CREATE]
    (got,) = _in_sandbox(host, [[*run, "from the worker"]])
    assert got == ["ok"]
    conn = kbc.connect()
    try:
        kb.create_task(conn, title="from the host")
        titles = {row[0] for row in conn.execute("SELECT title FROM tasks")}
    finally:
        conn.close()
    assert titles == {"from the worker", "from the host"}

    plan = _build(host)
    plan.close()
    assert ("kanban_db_relocate.py" in plan.warning) is not moved
    assert ("kanban_db_relocate.py" in plan.log_line().decode()) is not moved


@pytest.mark.parametrize("planted", ["data", "profiles/mine/logs"])
def test_a_planted_symlink_is_not_granted(tmp_path, planted):
    host = _fake_host(tmp_path)
    _move_board(host.root)
    link = host.root / planted
    if link.exists():
        link.rename(tmp_path / "old")
    link.symlink_to(host.home)
    with pytest.raises(kbs.SandboxUnavailable, match="is a symlink"):
        kbs.build_sandbox(["true"], worker_env=host.env, workspace=host.ws, run_key="r", hermes_root=host.root,
                          home=host.home, assignee_home=host.root / "profiles" / "mine", bwrap="/usr/bin/bwrap",
                          tenant="app")


@needs_bwrap
@pytest.mark.parametrize("repoint", [
    "cd kanban/db && mv kanban.db real.db && ln -s ../../kanban.db.init.lock kanban.db",
    "cd kanban && mv db db2 && ln -s .. db",
    "rm kanban/db/kanban.db",
])
def test_a_worker_cannot_turn_the_next_root_writable_through_the_board(host, repoint):
    (host.root / "kanban.db.init.lock").touch()
    (got,) = _in_sandbox(host, [["run", "sh", "-c", f"cd {host.root} && {repoint}"]])
    assert got == ["ok"]
    with pytest.raises(kbs.SandboxUnavailable, match="does not lead to a regular file"):
        _build(host)


@needs_bwrap
@pytest.mark.parametrize("plant", [
    "ln -s ../../skills kanban/workspaces/t_next",
    "ln -s ../../.. kanban/workspaces/t_next",                                # out of the root
    "mv kanban/workspaces kanban/old && ln -s .. kanban/workspaces",          # a linked parent
])
def test_a_planted_workspace_link_is_refused(host, plant):
    workspaces, planted = host.root / "kanban" / "workspaces", host.root / "kanban" / "workspaces" / "t_next"
    workspaces.mkdir(exist_ok=True)
    (host.root / "t_next").mkdir()
    (host.root / "kanban" / "t_next").mkdir()
    (got,) = _in_sandbox(host, [["run", "sh", "-c", f"cd {host.root} && {plant}"]])
    assert got != ["ok"] and not os.path.lexists(planted)
    subprocess.run(["sh", "-c", plant], cwd=host.root, check=True)  # one planted before this limit existed
    with pytest.raises(kbs.SandboxUnavailable if "mv" in plant else kbs.WorkspaceRefused):
        _build(host, workspace=planted)


def test_a_workspace_link_counts_by_where_it_leads(tmp_path):
    root, src = tmp_path / "real" / "hermes", tmp_path / "src"
    for folder in (root / "kanban" / "workspaces" / "t_1", root / "skills", src / "new"):
        folder.mkdir(parents=True)
    (tmp_path / "alias").symlink_to("real")          # the root under a second name
    (src / "old").symlink_to("new")                  # a renamed project folder
    (src / "into").symlink_to(root / "skills")
    for ws in (root / "kanban/workspaces/t_1", tmp_path / "alias/hermes/kanban/workspaces/t_1", src / "old"):
        for spelling in (root, tmp_path / "alias" / "hermes"):
            kbs.allowed_workspace_root(ws, hermes_root=spelling, listed=[src / "new"])
    with pytest.raises(kbs.WorkspaceRefused):
        kbs.allowed_workspace_root(src / "into", hermes_root=root, listed=[src / "new"])


@needs_bwrap
@pytest.mark.parametrize("moved", [True, False])
def test_the_selftest_fails_on_an_unmoved_board(sandbox_base_dir, monkeypatch, moved):
    host = _prepare(_bwrap_fake_host(sandbox_base_dir))
    if moved:
        _move_board(host.root)
    monkeypatch.setattr("pathlib.Path.home", lambda: host.home)
    for key, value in {**host.env, "HERMES_KANBAN_DB": str(host.root / "kanban.db")}.items():
        monkeypatch.setenv(key, value)
    out = io.StringIO()
    kbs.run_selftest(hermes_root=host.root, as_json=True, stream=out)
    ok = {r["check"]: r["ok"] for r in json.loads(out.getvalue())["checks"]}
    assert ok["kanban.db moved out of the hermes root"] is moved
    assert ok["kanban DB write lock"] and ok["kanban DB lock file writable"]
    for path in (host.root, *(host.root / d for d in kbs.READONLY_PROBE_DIRS)):
        assert ok[f"control path {path} read-only"] is moved
