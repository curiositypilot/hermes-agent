"""``kanban.sandbox_private_paths``: a tool folder a sandboxed tenant sees as its own copy, never the host's."""
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli import kanban_sandbox as kbs
from tests.hermes_cli import test_kanban_sandbox as base
from tests.hermes_cli.test_kanban_sandbox import _bwrap_fake_host, _fake_host, _pairs, needs_bwrap

pytestmark = pytest.mark.platforms("linux")
sandbox_base_dir = base.bwrap_host_dir  # the shared fixture: a base dir outside the masked /tmp

# Runs each [verb, path, ...] of the JSON list in argv[1], prints one JSON list of results.
_WORKER = """
import json, os, shutil, sys
def do(verb, *p):
    try:
        if verb == "write":
            os.makedirs(os.path.dirname(p[0]), exist_ok=True)
            open(p[0], "w").write("worker")
        elif verb == "read":
            return open(p[0]).read()
        elif verb == "rename":
            os.rename(p[0], p[1])
        elif verb == "delete":
            shutil.rmtree(p[0])
        return "ok"
    except OSError as exc:
        return type(exc).__name__ + ": " + str(exc.strerror)
print(json.dumps([do(*step) for step in json.loads(sys.argv[1])]))
"""


def _build(host, private, command=("true",), tenant="app", **kw):
    return kbs.build_sandbox(list(command), worker_env=host.env, workspace=host.ws, run_key="t_pp-r1",
                             hermes_root=host.root, home=host.home, assignee_home=host.root / "profiles" / "mine",
                             bwrap=shutil.which("bwrap") or "/usr/bin/bwrap", private_paths=private, tenant=tenant, **kw)


def _argv(plan):
    plan.close()
    # fd numbers differ per build; everything else must be comparable.
    return ["FD" if i and plan.argv[i - 1] in ("--ro-bind-data", "--bind-fd") else a for i, a in enumerate(plan.argv)]


def _work(host, steps, private=("~/.gradle",), tenant="app"):
    plan = _build(host, private, [sys.executable, "-c", _WORKER, json.dumps(steps)], tenant)
    try:
        proc = subprocess.run(plan.argv, capture_output=True, text=True, timeout=60, env=plan.outer_env,
                              pass_fds=plan.pass_fds, check=False)
    finally:
        plan.close()
    assert proc.stdout, proc.stderr
    return json.loads(proc.stdout)


def _gradle(host):
    gradle = host.home / ".gradle"
    (gradle / "wrapper").mkdir(parents=True)
    (gradle / "wrapper" / "gradle").write_text("host")
    return gradle


def _store(host, tenant="app"):
    return host.home / ".local/share/hermes-sandbox" / tenant


def _tree(folder):
    return {str(p.relative_to(folder)): p.read_text() for p in folder.rglob("*") if p.is_file()}


# --- in a real sandbox ----------------------------------------------------------------------

@needs_bwrap
def test_what_a_worker_plants_stays_in_its_tenants_copy(sandbox_base_dir):
    host = _bwrap_fake_host(sandbox_base_dir)
    gradle, copy = _gradle(host), _store(host) / ".gradle"
    copy.parent.mkdir(parents=True)
    shutil.copytree(gradle, copy)
    init, launcher = gradle / "init.d" / "x.gradle", gradle / "wrapper" / "gradle"
    got = _work(host, [["read", str(launcher)], ["write", str(init)], ["write", str(launcher)]])
    assert got == ["host", "ok", "ok"]
    assert _tree(gradle) == {"wrapper/gradle": "host"}
    assert _tree(copy) == {"wrapper/gradle": "worker", "init.d/x.gradle": "worker"}
    assert _work(host, [["read", str(init)], ["read", str(launcher)]]) == ["worker", "worker"]


@needs_bwrap
def test_renaming_or_deleting_the_folder_does_not_reach_the_host(sandbox_base_dir):
    host = _bwrap_fake_host(sandbox_base_dir)
    gradle = _gradle(host)
    got = _work(host, [["write", str(gradle / "f")], ["rename", str(gradle), f"{gradle}2"], ["delete", str(gradle)]])
    assert got[0] == "ok" and "ok" not in got[1:]
    assert _tree(gradle) == {"wrapper/gradle": "host"} and not Path(f"{gradle}2").exists()


@needs_bwrap
def test_no_worker_writes_a_copy_by_its_own_path(sandbox_base_dir):
    host = _bwrap_fake_host(sandbox_base_dir)
    _gradle(host)
    for tenant in ("app", "other"):
        _work(host, [], tenant=tenant)
    got = _work(host, [["write", str(_store(host, t) / ".gradle" / "f")] for t in ("app", "other")])
    assert ["Read-only file system" in r for r in got] == [True, True]
    assert _tree(_store(host).parent) == {}


# --- what is refused ------------------------------------------------------------------------

@pytest.mark.parametrize("private", [
    ["src/app"],                       # relative
    ["~"],                             # the home folder
    ["/usr"],                          # outside it
    ["~/.ssh"], ["~/.config"],         # is, contains a mask
    ["~/.hermes/cron"],                # a control path
    ["~/.hermes/data"],                # inside a folder every worker may write
    ["~/.cache/tool"],
    ["~/.local/share/hermes-sandbox"],
    ["~/src"], ["~/src/shared"], ["~/src/shared/sub"],  # contains, is, sits inside a sandbox_rw_paths folder
    ["~/ws"],                          # a sandbox_workspaces folder
    ["~/tool", "~/tool/sub"], ["~/tool/sub", "~/tool"], ["~/tool", "~/link"],
])
def test_refused_folder_fails_the_build_and_creates_nothing(tmp_path, private):
    host = _fake_host(tmp_path)
    for folder in ("src/shared/sub", "ws", "tool/sub", ".cache/tool", ".hermes/cron"):
        (host.home / folder).mkdir(parents=True)
    (host.home / "link").symlink_to("tool")
    with pytest.raises(kbs.SandboxUnavailable, match="sandbox_private_paths"):
        _build(host, private, rw_paths=["~/src/shared"], workspaces=["~/ws"])
    assert not _store(host).parent.exists()


@pytest.mark.parametrize("tenant", ["..", ".", "a/b", "", None, "a b"])
def test_a_tenant_name_that_is_no_folder_name_is_refused(tmp_path, tenant):
    host = _fake_host(tmp_path)
    _gradle(host)
    with pytest.raises(kbs.SandboxUnavailable, match="folder name"):
        _build(host, ["~/.gradle"], tenant=tenant)


@pytest.mark.parametrize("link", ["", "app", "app/tool", "app/tool/sub"])
def test_a_link_in_the_store_path_is_refused(tmp_path, link):
    host = _fake_host(tmp_path)
    (host.home / "tool" / "sub").mkdir(parents=True)
    elsewhere = host.home / "elsewhere"
    (elsewhere / "app" / "tool" / "sub").mkdir(parents=True)
    path = _store(host).parent / link
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(elsewhere)
    with pytest.raises(kbs.SandboxUnavailable, match="not a plain folder"):
        _build(host, ["~/tool/sub"])


@pytest.mark.parametrize("listed", ["~/.local/share", "~/.local/share/hermes-sandbox",
                                    "~/.local/share/hermes-sandbox/other/.gradle"])
@pytest.mark.parametrize("key", ["rw_paths", "workspaces"])
def test_the_copies_cannot_be_granted_another_way(tmp_path, listed, key):
    host = _fake_host(tmp_path)
    (_store(host, "other") / ".gradle").mkdir(parents=True)
    with pytest.raises(kbs.SandboxUnavailable, match=f"sandbox_{key}"):
        _build(host, [], **{key: [listed]})


def test_a_list_instead_of_a_tenant_map_is_refused():
    with pytest.raises(kbs.SandboxUnavailable):
        kbs.tenant_private_paths({"sandbox_private_paths": ["~/.gradle"]}, "app")


# --- what is allowed ------------------------------------------------------------------------

def test_allowed_folders_are_mounted_from_the_copy_before_the_masks(tmp_path):
    host = _fake_host(tmp_path)
    for folder in (".gradle", ".gradle-x", ".local/share/kotlin"):
        (host.home / folder).mkdir(parents=True)
    argv = _argv(_build(host, ["~/.gradle-x", "~/.local/share/kotlin"], rw_paths=["~/.gradle"]))
    binds = _pairs(argv, "--bind")
    for folder in (".gradle-x", ".local/share/kotlin"):
        store = _store(host) / folder
        assert (str(store), str(host.home / folder)) in binds
        assert argv.index(str(store)) < argv.index("/dev/null")
    assert (str(host.home / ".gradle"), str(host.home / ".gradle")) in binds


def test_a_missing_copy_is_created_private_with_a_warning_once(tmp_path):
    host = _fake_host(tmp_path)
    _gradle(host)
    first, second = _build(host, ["~/.gradle"]), _build(host, ["~/.gradle"])
    copy = _store(host) / ".gradle"
    assert str(copy) in first.warning and str(copy) not in second.warning
    assert [p.stat().st_mode & 0o777 for p in (copy, copy.parent, copy.parent.parent)] == [0o700] * 3
    assert _argv(first) == _argv(second)


def test_no_listed_or_a_missing_folder_leaves_the_arguments_unchanged(tmp_path):
    host = _fake_host(tmp_path)
    plain = _argv(_build(host, [], tenant=None))
    assert _argv(_build(host, [])) == plain == _argv(_build(host, ["~/gone"]))
    assert not _store(host).exists()


# --- wiring ---------------------------------------------------------------------------------

def test_only_the_listed_tenant_gets_its_folders(tmp_path, monkeypatch):
    from hermes_cli.config import DEFAULT_CONFIG
    assert DEFAULT_CONFIG["kanban"]["sandbox_private_paths"] == {}
    host = _fake_host(tmp_path)
    cfg = {"sandbox": "bwrap", "sandbox_private_paths": {"app": ["~/.gradle"]}}
    seen = {}
    monkeypatch.setattr(kbs, "_kanban_config", lambda: cfg)
    monkeypatch.setattr(kbs, "build_sandbox", lambda command, **kw: seen.update({kw["tenant"]: kw}) or SimpleNamespace())
    for tenant in ("app", "pilot"):
        kbs.plan_for_managed_worker({"tenant": tenant, "skills": [], "workspace": str(host.ws), "task_id": "t_1",
                                     "run_id": 1}, ["true"], worker_env=host.env, profile_home=host.root)
    assert {t: kw["private_paths"] for t, kw in seen.items()} == {"app": ["~/.gradle"], "pilot": []}


@needs_bwrap
def test_preflight_checks_the_folders_and_creates_nothing(tmp_path, monkeypatch):
    host = _fake_host(tmp_path)
    _gradle(host)
    monkeypatch.setattr(Path, "home", lambda: host.home)
    monkeypatch.setenv("HERMES_HOME", str(host.root))
    cfg = {"sandbox": "bwrap", "sandbox_private_paths": {"app": ["~/.gradle"]}}
    monkeypatch.setattr(kbs, "_kanban_config", lambda: cfg)
    task = SimpleNamespace(id="t_1", tenant="app", skills=[])
    assert kbs.thin_client_preflight(task) == b""
    assert not _store(host).parent.exists()
    cfg["sandbox_rw_paths"] = {"app": ["~/.gradle"]}
    with pytest.raises(kbs.SandboxUnavailable, match="sandbox_private_paths"):
        kbs.thin_client_preflight(task)


# --- self-test ------------------------------------------------------------------------------

@needs_bwrap
@pytest.mark.parametrize("bound_to", ["copy", "host"])
def test_selftest_fails_when_the_worker_writes_the_hosts_folder(sandbox_base_dir, monkeypatch, bound_to):
    host = _bwrap_fake_host(sandbox_base_dir)
    gradle = _gradle(host)
    monkeypatch.setattr(Path, "home", lambda: host.home)
    for key, value in host.env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(kbs, "_kanban_config", lambda: {"sandbox_private_paths": {"app": ["~/.gradle"]}})
    if bound_to == "host":
        monkeypatch.setattr(kbs, "_private_binds", lambda pairs: (["--bind", str(gradle), str(gradle)], ""))
    out = io.StringIO()
    kbs.run_selftest(hermes_root=host.root, as_json=True, stream=out, tenant="app")
    rows = {r["check"]: r["ok"] for r in json.loads(out.getvalue())["checks"]}
    assert rows[f"private folder {gradle} writable"]
    assert rows[f"private folder {gradle} is not the host's"] is (bound_to == "copy")
    assert _tree(gradle) == {"wrapper/gradle": "host"}
    assert not any(_tree(d) for d in [_store(host)] if d.exists())
