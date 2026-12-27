"""``kanban.sandbox_rw_paths``: a sandboxed tenant's own writable folders, and what is refused."""
import io
import json
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from hermes_cli import kanban_sandbox as kbs
from tests.hermes_cli import test_kanban_sandbox as base
from tests.hermes_cli.test_kanban_sandbox import _bwrap_fake_host, _fake_host, needs_bwrap

pytestmark = pytest.mark.platforms("linux")
sandbox_base_dir = base.bwrap_host_dir  # the shared fixture: a base dir outside the masked /tmp


def _build(host, listed, command=("true",), run_key="t_rw-r1"):
    return kbs.build_sandbox(list(command), worker_env=host.env, workspace=host.ws, run_key=run_key,
                             hermes_root=host.root, home=host.home, assignee_home=host.root / "profiles" / "mine",
                             bwrap=shutil.which("bwrap") or "/usr/bin/bwrap", rw_paths=listed, tenant="app")


def _argv(host, listed):
    plan = _build(host, listed)
    plan.close()
    # fd numbers differ per build; everything else must be comparable.
    return ["FD" if i and plan.argv[i - 1] in ("--ro-bind-data", "--bind-fd") else a for i, a in enumerate(plan.argv)]


def _plan_for(host, monkeypatch, cfg, tenant):
    monkeypatch.setattr(kbs, "_kanban_config", lambda: cfg)
    seen = {}
    monkeypatch.setattr(kbs, "build_sandbox", lambda command, **kw: seen.update(kw) or SimpleNamespace())
    kbs.plan_for_managed_worker({"tenant": tenant, "skills": [], "workspace": str(host.ws), "task_id": "t_1",
                                 "run_id": 1}, ["true"], worker_env=host.env, profile_home=host.root,
                                allow_control_socket=None)
    return list(seen["rw_paths"])


def test_default_is_empty_and_only_the_listed_tenant_gets_its_folders(tmp_path, monkeypatch):
    from hermes_cli.config import DEFAULT_CONFIG
    assert DEFAULT_CONFIG["kanban"]["sandbox_rw_paths"] == {}
    host = _fake_host(tmp_path)
    cfg = {"sandbox": "bwrap", "sandbox_tenants": ["app", "pilot"], "sandbox_rw_paths": {"app": ["~/src/app"]}}
    assert _plan_for(host, monkeypatch, cfg, "app") == ["~/src/app"]
    monkeypatch.undo()
    assert _plan_for(host, monkeypatch, cfg, "pilot") == []


def test_no_listed_folder_leaves_the_arguments_unchanged(tmp_path):
    host = _fake_host(tmp_path)
    app = host.home / "src" / "app"
    app.mkdir(parents=True)
    plain, granted = _argv(host, []), _argv(host, ["~/src/app"])
    i = granted.index(str(app))
    assert granted[i - 1:i + 2] == ["--bind", str(app), str(app)]
    assert granted[:i - 1] + granted[i + 2:] == plain


def test_masks_are_applied_after_the_listed_folders(tmp_path):
    host = _fake_host(tmp_path)
    app = host.home / "src" / "app"
    browser = host.root / "profiles" / "other" / "browser-profile"
    for d in (app, browser):
        d.mkdir(parents=True)
    argv = _argv(host, [str(app)])
    assert str(browser) in argv
    masks = [i for i, a in enumerate(argv)
             if (a == "--tmpfs" and argv[i + 1].startswith(str(host.home)))
             or (a == "--ro-bind" and argv[i + 1] == "/dev/null")]
    assert masks and argv.index(str(app)) < min(masks)


@pytest.mark.parametrize("listed", [
    "~/.ssh",                    # is a mask
    "~/.config",                 # contains one
    "~/.ssh/sub",                # sits inside one
    "~/.gemini",                 # a mask that does not exist on this host
    "~/.hermes",                 # contains the Hermes secrets
    "~/.hermes/cache/scratch",   # other runs' scratch
    "~", "~/", "/", "~/src/..",  # contain the home folder
    "src/app",                   # relative
    "~/link",                    # symlink to a mask
    "~/.bashrc",                 # a file
])
def test_refused_folder_fails_the_build(tmp_path, listed):
    host = _fake_host(tmp_path)
    (host.home / "src").mkdir()
    (host.home / "link").symlink_to(host.home / ".ssh")
    with pytest.raises(kbs.SandboxUnavailable, match="sandbox_rw_paths"):
        _build(host, [listed])


def test_a_list_instead_of_a_tenant_map_is_refused():
    with pytest.raises(kbs.SandboxUnavailable):
        kbs.tenant_rw_paths({"sandbox_rw_paths": ["~/src/app"]}, "app")


def test_missing_folder_is_skipped(tmp_path):
    host = _fake_host(tmp_path)
    assert _argv(host, ["~/src/gone"]) == _argv(host, [])


@needs_bwrap
def test_worker_writes_the_listed_folder_and_no_sibling(sandbox_base_dir):
    host = _bwrap_fake_host(sandbox_base_dir)
    for name in ("app", "other"):
        (host.home / "src" / name).mkdir(parents=True)
    script = ("import sys\n"
              "for p in sys.argv[1:]:\n"
              "    try: open(p + '/f', 'w').close(); print('ok')\n"
              "    except OSError: print('refused')\n")
    plan = _build(host, ["~/src/app"], [sys.executable, "-c", script, str(host.home / "src/app"),
                                        str(host.home / "src/other"), str(host.home / ".ssh")])
    try:
        proc = subprocess.run(plan.argv, capture_output=True, text=True, timeout=60, env=plan.outer_env,
                              pass_fds=plan.pass_fds, check=False)
    finally:
        plan.close()
    assert proc.stdout.split()[:2] == ["ok", "refused"], proc.stderr
    assert (host.home / "src/app/f").exists() and not (host.home / ".ssh/f").exists()


@pytest.mark.parametrize("folder_exists", [True, False])
def test_probe_checks_each_tenant_folder(tmp_path, folder_exists):
    app = tmp_path / "app"
    if folder_exists:
        app.mkdir()
    checks = kbs._probe_rw_paths([str(app)], "k")
    assert [c["ok"] for c in checks] == [folder_exists]
    assert not folder_exists or list(app.iterdir()) == []


def test_selftest_reports_a_refused_tenant_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(kbs, "_kanban_config", lambda: {"sandbox_rw_paths": {"app": ["~"]}})
    out = io.StringIO()
    assert kbs.run_selftest(as_json=True, stream=out, tenant="app") != 0
    assert "home folder" in json.dumps(out.getvalue())
