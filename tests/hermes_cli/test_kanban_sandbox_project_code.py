"""A granted project folder keeps its ``code`` folder read-only: the host runs repos in it."""
import shutil
import subprocess
import sys

import pytest

from hermes_cli import kanban_sandbox as kbs
from tests.hermes_cli import test_kanban_sandbox as base
from tests.hermes_cli.test_kanban_sandbox import _bwrap_fake_host, _fake_host, needs_bwrap

pytestmark = pytest.mark.platforms("linux")
sandbox_base_dir = base.bwrap_host_dir  # the shared fixture: a base dir outside the masked /tmp

WRITE = ("import sys\n"
         "for p in sys.argv[1:]:\n"
         "    try: open(p + '/f', 'w').close(); print('ok')\n"
         "    except OSError: print('refused')\n")


def _project(host):
    project = host.home / "workspace" / "projects" / "pilot"
    for repo in ("panel", "app"):
        (project / "code" / repo).mkdir(parents=True)
    return project


def _build(host, listed, command=("true",), ws=None):
    return kbs.build_sandbox(list(command), worker_env=host.env, workspace=ws or host.ws, run_key="t_code-r1",
                             hermes_root=host.root, home=host.home, assignee_home=host.root / "profiles" / "mine",
                             bwrap=shutil.which("bwrap") or "/usr/bin/bwrap", rw_paths=listed, tenant="app")


def _writes(host, listed, folders, ws=None):
    plan = _build(host, listed, [sys.executable, "-c", WRITE, *map(str, folders)], ws=ws)
    try:
        proc = subprocess.run(plan.argv, capture_output=True, text=True, timeout=60, env=plan.outer_env,
                              pass_fds=plan.pass_fds, check=False)
    finally:
        plan.close()
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.split()


@needs_bwrap
def test_notes_are_writable_and_code_is_not(sandbox_base_dir):
    host = _bwrap_fake_host(sandbox_base_dir)
    project = _project(host)
    folders = [project, project / "code", project / "code" / "panel"]
    assert _writes(host, [str(project)], folders) == ["ok", "refused", "refused"]


@needs_bwrap
def test_a_repo_named_by_a_grant_is_writable_and_its_neighbour_is_not(sandbox_base_dir):
    host = _bwrap_fake_host(sandbox_base_dir)
    project = _project(host)
    app, panel = project / "code" / "app", project / "code" / "panel"
    assert _writes(host, [str(app), str(project)], [app, panel]) == ["ok", "refused"]
    assert _writes(host, [str(app)], [app, panel, project]) == ["ok", "refused", "refused"]


@needs_bwrap
def test_a_project_folder_as_workspace_does_not_reopen_code(sandbox_base_dir):
    host = _bwrap_fake_host(sandbox_base_dir)
    project = _project(host)
    folders = [project, project / "code" / "panel"]
    assert _writes(host, [str(project)], folders, ws=project) == ["ok", "refused"]


def test_a_workspace_in_closed_code_is_refused(tmp_path):
    host = _fake_host(tmp_path)
    project = _project(host)
    with pytest.raises(kbs.WorkspaceRefused):
        _build(host, [str(project)], ws=project / "code" / "panel")
    _build(host, [str(project), str(project / "code" / "panel")], ws=project / "code" / "panel").close()


def test_granting_the_code_folder_itself_opens_it(tmp_path):
    host = _fake_host(tmp_path)
    code = _project(host) / "code"
    assert kbs.project_code_dirs([code.parent], host.home) == [code]
    assert kbs.project_code_dirs([code], host.home) == []
    assert kbs.project_code_dirs([code.parent, code], host.home) == []


READ = ("import sys\n"
        "for p in sys.argv[1:]:\n"
        "    try: print('read' if open(p).read() else 'hidden')\n"
        "    except OSError: print('hidden')\n")


@needs_bwrap
def test_credentials_under_workspace_are_hidden(sandbox_base_dir):
    host = _bwrap_fake_host(sandbox_base_dir)
    project = _project(host)
    note = project / "README.md"
    secret = [host.home / "workspace" / "backups" / "chat" / ".env",
              host.home / "workspace" / "archive" / "buzz-removed-2027-01-01" / "secrets" / "owner.nsec",
              host.home / "workspace" / "projects" / "finance-management" / "secrets" / "bank.pem"]
    for path in (*secret, note):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x")
    plan = _build(host, [str(project)], [sys.executable, "-c", READ, *map(str, secret), str(note)])
    try:
        proc = subprocess.run(plan.argv, capture_output=True, text=True, timeout=60, env=plan.outer_env,
                              pass_fds=plan.pass_fds, check=False)
    finally:
        plan.close()
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.split() == ["hidden"] * len(secret) + ["read"]
