"""A sandboxed worker cannot write the Hermes files that decide what runs outside the sandbox."""
import json
import os
import subprocess
import sys

import pytest

from hermes_cli import kanban_sandbox as kbs
from tests.hermes_cli import test_kanban_sandbox as base
from tests.hermes_cli.test_kanban_sandbox import _bwrap_fake_host, _fake_host, needs_bwrap

pytestmark = pytest.mark.platforms("linux")
sandbox_base_dir = base.bwrap_host_dir  # the shared fixture: a base dir outside the masked /tmp

# Reads one JSON list of [verb, path, ...] per stdin line, answers with one JSON list of results.
_WORKER = """
import json, os, subprocess, sys
def do(verb, *p):
    try:
        if verb == "write":
            os.makedirs(os.path.dirname(p[0]), exist_ok=True)
            open(p[0], "a").close()
        elif verb == "rename":
            os.rename(p[0], p[1])
        elif verb == "run":
            r = subprocess.run(p, capture_output=True, text=True)
            return "ok" if r.returncode == 0 else r.stderr
        return "ok"
    except OSError as exc:
        return type(exc).__name__ + ": " + str(exc.strerror)
for line in sys.stdin:
    print(json.dumps([do(*step) for step in json.loads(line)]), flush=True)
"""


@pytest.fixture(params=["unmoved", "moved"])
def host(sandbox_base_dir, request):
    """A fake host whose board is still in the root (root writable) or in kanban/db (root read-only)."""
    host = _bwrap_fake_host(sandbox_base_dir)
    host.moved = request.param == "moved"
    for home in (host.root, host.root / "profiles" / "mine"):
        for name in kbs.CONTROL_FILES:
            (home / name).write_text("x: 1\n")
    (host.root / "cron").mkdir()
    (host.root / "cron" / "jobs.json").write_text("{}")
    if host.moved:
        (host.root / "kanban" / "db").mkdir(parents=True)
        (host.root / "kanban" / "db" / "kanban.db").write_text("")
        (host.root / "kanban.db").symlink_to("kanban/db/kanban.db")
    else:
        (host.root / "kanban.db").write_text("")
    (host.root / "skills").mkdir()
    _git(host.root, "init", "-q")
    (host.root / "hermes-agent").mkdir()
    return host


def _git(cwd, *args):
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *args], cwd=cwd, check=True,
                   capture_output=True)


def _in_sandbox(host, *batches, workspace=None, between=None, own_records=(), rw_paths=()):
    """Results of each batch of steps, run by one worker; ``between`` runs on the host after the first."""
    plan = kbs.build_sandbox([sys.executable, "-c", _WORKER], worker_env=host.env, workspace=workspace or host.ws,
                             run_key="t_cp-r1", hermes_root=host.root, home=host.home, tenant="app",
                             assignee_home=host.root / "profiles" / "mine", own_records=own_records,
                             rw_paths=rw_paths)
    try:
        proc = subprocess.Popen(plan.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, env=plan.outer_env, pass_fds=plan.pass_fds)
    finally:
        plan.close()
    results = []
    try:
        for i, steps in enumerate(batches):
            proc.stdin.write(json.dumps(steps) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            assert line, proc.stderr.read()
            results.append(json.loads(line))
            if i == 0 and between:
                between()
    finally:
        proc.communicate(timeout=60)
    return results


@needs_bwrap
def test_control_paths_refuse_a_write_and_the_rest_stays_writable(host):
    root, mine = host.root, host.root / "profiles" / "mine"
    # .git/commondir would let the worker choose the hooks the next host commit runs.
    # scripts/, hooks/, plugins/ and bin/ do not exist on this host: the worker must not create them.
    closed = [str(home / name) for home in (root, mine, root / "profiles" / "other") for name in kbs.CONTROL_DIRS]
    closed = [f"{d}/new/f" for d in closed] + [f"{d}/f" for d in closed]
    closed += [str(home / name) for home in (root, mine) for name in kbs.CONTROL_FILES]
    closed += [str(root / p) for p in ("hermes-agent/run_agent.py", ".git/hooks/post-commit", ".git/config",
                                       ".git/index", ".git/commondir", "cron/jobs.json", "profiles/new/cron/jobs.json")]
    opened = [str(root / p) for p in ("kanban.db", "data/postflight/f", "profiles/mine/logs/f")]
    rest = [str(root / p) for p in ("skills/f", "profiles/mine/state.db")]
    closed, opened = (closed + rest, opened) if host.moved else (closed, opened + rest)
    got_closed, got_open = _in_sandbox(host, [["write", p] for p in closed], [["write", p] for p in opened])
    assert {p: r for p, r in zip(closed, got_closed) if "Read-only file system" not in r} == {}
    assert dict(zip(opened, got_open)) == dict.fromkeys(opened, "ok")
    assert not (root / "profiles" / "new").exists()


@needs_bwrap
def test_a_parent_cannot_be_renamed_away(host):
    names = [host.root / "profiles", host.root / "profiles" / "mine", host.root / ".git", host.root / "cron"]
    (got,) = _in_sandbox(host, [["rename", str(p), f"{p}2"] for p in names])
    assert "ok" not in got
    assert all(p.is_dir() for p in names)


@needs_bwrap
def test_cron_stays_read_only_after_the_host_replaces_the_job_file(host):
    jobs = host.root / "cron" / "jobs.json"

    def replace():
        fresh = jobs.with_suffix(".tmp")
        fresh.write_text('{"new": 1}')
        os.replace(fresh, jobs)

    before, after = _in_sandbox(host, [["write", str(jobs)]], [["write", str(jobs)]], between=replace)
    assert "Read-only" in before[0] and "Read-only" in after[0]


@needs_bwrap
@pytest.mark.parametrize("workspace", ["scripts", ".", "hermes-agent", "profiles", "profiles/mine",
                                       "profiles/mine/cron", ".git"])
def test_a_workspace_cannot_be_or_reopen_a_control_path(host, workspace):
    refused = host.root / workspace
    refused.mkdir(parents=True, exist_ok=True)
    with pytest.raises(kbs.WorkspaceRefused):
        _in_sandbox(host, [], workspace=refused)
    steps = [["write", str(p)] for p in (host.root / "scripts" / "f", host.root / "hermes-agent" / "f",
                                          host.root / "profiles/mine/cron/f")]
    if host.moved:
        steps += [["write", str(host.root / ".git" / "commondir")],
                  ["rename", str(host.root / "profiles/mine"), str(host.root / "profiles/m2")]]
    (got,) = _in_sandbox(host, steps)  # the same paths, from an allowed workspace
    assert "ok" not in got, got
    assert all("Read-only" in r for r in got[:3]), got


@needs_bwrap
def test_a_worktree_of_the_live_checkout_can_commit_but_not_touch_the_checkout(host):
    agent = host.root / "hermes-agent"
    _git(agent, "init", "-q")
    _git(agent, "commit", "-q", "--allow-empty", "-m", "init")
    ws, sibling = agent / ".worktrees" / "t_1", agent / ".worktrees" / "t_2"
    for tree in (ws, sibling):
        _git(agent, "worktree", "add", "-q", str(tree), "-b", tree.name)
    commit = ["git", "-C", str(ws), "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "w"]
    (got,) = _in_sandbox(host, [["write", str(ws / "f")], ["run", "git", "-C", str(ws), "add", "f"], ["run", *commit],
                                ["write", str(agent / "run_agent.py")], ["write", str(sibling / "f")]], workspace=ws)
    assert got[:3] == ["ok"] * 3
    assert "Read-only" in got[3] and "Read-only" in got[4]


@pytest.mark.parametrize("listed", ["scripts/sub", "cron", "hermes-agent/apps", "profiles", "profiles/new",
                                    "profiles/mine/plugins"])
def test_a_tenant_folder_inside_a_control_path_is_refused(tmp_path, listed):
    host = _fake_host(tmp_path)
    (host.root / listed).mkdir(parents=True, exist_ok=True)
    with pytest.raises(kbs.SandboxUnavailable, match="overlaps the"):
        kbs.resolve_rw_paths([str(host.root / listed)], hermes_root=host.root, home=host.home, runtime_dir=None)


def test_the_selftest_probe_fails_on_a_writable_control_path(tmp_path):
    (tmp_path / "cron").mkdir()
    (tmp_path / "config.yaml").write_text("a: 1\n")
    results = kbs._probe_control_paths([str(tmp_path / "cron"), str(tmp_path / "config.yaml")], "x")
    assert [r["ok"] for r in results] == [False, False]
    assert not list((tmp_path / "cron").iterdir()) and (tmp_path / "config.yaml").read_text() == "a: 1\n"
