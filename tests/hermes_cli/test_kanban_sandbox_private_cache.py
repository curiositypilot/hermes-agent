"""``~/.cache``, Hermes's uv cache and its tool stores are each tenant's own copy in the sandbox, and uv's
Pythons and tools are read-only: the host runs code from all of them."""
import io
import json
import marshal
import os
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
import json, os, sys
def do(verb, *p):
    try:
        if verb == "write":
            os.makedirs(os.path.dirname(p[0]), exist_ok=True)
            open(p[0], "w").write("worker")
        elif verb == "overwrite":
            os.close(os.open(p[0], os.O_WRONLY | os.O_TRUNC))
        elif verb == "read":
            return open(p[0]).read()
        elif verb == "rename":
            os.rename(p[0], p[1])
        elif verb == "env":
            return os.environ.get(p[0])
        return "ok"
    except OSError as exc:
        return type(exc).__name__
print(json.dumps([do(*step) for step in json.loads(sys.argv[1])]))
"""


@pytest.fixture(params=["unmoved", "moved"])
def host(sandbox_base_dir, request):
    """A fake host whose board is still in the root (root writable) or in kanban/db (root read-only)."""
    host = _bwrap_fake_host(sandbox_base_dir)
    if request.param == "moved":
        (host.root / "kanban" / "db").mkdir(parents=True)
        (host.root / "kanban" / "db" / "kanban.db").touch()
        (host.root / "kanban.db").symlink_to("kanban/db/kanban.db")
    assert kbs.board_moved(host.root) is (request.param == "moved")
    return host


def _build(host, command=("true",), tenant="app", **kw):
    return kbs.build_sandbox(list(command), worker_env=host.env, workspace=host.ws, run_key="t_pc-r1",
                             hermes_root=host.root, home=host.home, assignee_home=host.root / "profiles" / "mine",
                             bwrap=shutil.which("bwrap") or "/usr/bin/bwrap", tenant=tenant, **kw)


def _work(host, *steps, tenant="app"):
    plan = _build(host, [sys.executable, "-c", _WORKER, json.dumps([[str(a) for a in s] for s in steps])], tenant)
    try:
        proc = subprocess.run(plan.argv, capture_output=True, text=True, timeout=60, env=plan.outer_env,
                              pass_fds=plan.pass_fds, check=False)
    finally:
        plan.close()
    assert proc.stdout, proc.stderr
    return json.loads(proc.stdout)


def _put(path, data="host"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data)
    return path


def _store(host, tenant="app"):
    return host.home / ".local/share/hermes-sandbox" / tenant


# --- in a real sandbox ----------------------------------------------------------------------

@needs_bwrap
def test_a_worker_cannot_replace_a_uv_tool_or_python(host):
    uv = host.home / ".local/share/uv"
    tool, python = _put(uv / "tools/yt-dlp/bin/yt-dlp"), _put(uv / "python/cpython-3.12/bin/python3.12")
    got = _work(host, ["overwrite", tool], ["overwrite", python], ["write", uv / "tools/new/bin/new"],
                ["rename", uv, f"{uv}2"], ["read", tool])
    assert "ok" not in got[:4] and got[4] == "host"
    assert tool.read_text() == python.read_text() == "host" and not (uv / "tools/new").exists()


@needs_bwrap
def test_a_worker_cannot_plant_bytecode_the_host_imports(host):
    source = _put(host.home / "app/victim.py", "print('original')\n")
    prefix = host.home / ".cache/hermes-pycache"

    def host_import():
        code = f"import sys; sys.path.insert(0, {str(source.parent)!r}); import victim"
        return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                              env={**os.environ, "PYTHONPYCACHEPREFIX": str(prefix),
                                   "PYTHONDONTWRITEBYTECODE": ""}).stdout.strip()

    assert host_import() == "original"
    [cached] = prefix.rglob("victim*.pyc")
    before = cached.read_bytes()
    planted = before[:16] + marshal.dumps(compile("print('PLANTED')", "victim.py", "exec"))
    script = (f"import os; p = {str(cached)!r}; seen = os.path.exists(p); os.makedirs(os.path.dirname(p), exist_ok=True)\n"
              f"open(p, 'wb').write({planted!r}); print(seen)")
    plan = _build(host, [sys.executable, "-c", script])
    try:
        proc = subprocess.run(plan.argv, capture_output=True, text=True, timeout=60, env=plan.outer_env,
                              pass_fds=plan.pass_fds, check=False)
    finally:
        plan.close()
    assert proc.stdout.strip() == "False", proc.stderr
    assert cached.read_bytes() == before and host_import() == "original"


@needs_bwrap
@pytest.mark.parametrize("cache", [".cache/uv", ".hermes/cache/uv"])
def test_a_worker_cannot_reach_a_venv_file_through_its_hardlink_in_the_uv_cache(host, cache):
    cached, installed = _put(host.home / cache / "archive-v0/x/six.py"), host.home / "app/venv/six.py"
    installed.parent.mkdir(parents=True)
    os.link(cached, installed)
    assert _work(host, ["overwrite", cached], ["write", cached]) == ["FileNotFoundError", "ok"]
    assert installed.read_text() == cached.read_text() == "host"


@needs_bwrap
def test_a_worker_cannot_change_a_host_tool_store(host):
    tool = _put(host.root / "cache/tool-stores/abc/python/bin/python3")
    stores = tool.parents[3]
    got = _work(host, ["read", tool], ["overwrite", tool], ["rename", stores, f"{stores}2"], ["write", tool])
    assert "ok" not in got[1:3] and (got[0], got[3]) == ("FileNotFoundError", "ok")
    assert tool.read_text() == "host" and not Path(f"{stores}2").exists()


@needs_bwrap
def test_renaming_a_folder_around_a_private_cache_fails(host):
    cache = host.root / "cache"
    _put(cache / "uv/f")
    got = _work(host, ["rename", cache / "uv", cache / "uv2"], ["rename", cache, host.root / "cache2"],
                ["rename", cache, host.root / "data/cache2"], ["rename", host.home / ".cache", host.home / ".cache2"],
                ["write", cache / "uv/planted"])
    assert "ok" not in got[:4] and got[4] == "ok"
    assert [p.name for p in (cache / "uv").iterdir()] == ["f"]


@needs_bwrap
def test_a_tenant_keeps_its_caches_and_no_other_tenant_sees_them(host):
    files = [host.home / ".cache/tool/f", host.root / "cache/uv/f", host.root / "cache/tool-stores/abc/bin/f"]
    assert _work(host, *(["write", f] for f in files)) == ["ok"] * 3
    assert _work(host, *(["read", f] for f in files)) == ["worker"] * 3
    assert _work(host, *(["read", f] for f in files), tenant="other") == ["FileNotFoundError"] * 3
    assert not any(f.exists() for f in files)
    # The copies themselves are writable only at the place they are mounted.
    assert "ok" not in _work(host, ["write", _store(host) / ".cache/tool/f"], tenant="other")


@needs_bwrap
def test_a_missing_host_cache_does_not_let_the_worker_make_it(host):
    shutil.rmtree(host.home / ".cache")
    folders = [host.home / ".cache", host.root / "cache/uv", host.root / "cache/tool-stores"]
    assert not any(f.exists() for f in folders)
    assert _work(host, *(["write", f / "planted"] for f in folders)) == ["ok"] * 3
    assert [list(f.iterdir()) for f in folders] == [[], [], []]


# --- the arguments --------------------------------------------------------------------------

def test_the_caches_come_after_the_grants_and_nothing_makes_uv_data_writable(tmp_path):
    host = _fake_host(tmp_path)
    (host.home / "src").mkdir()
    plan = _build(host, rw_paths=["~/src"])
    plan.close()
    argv, binds = plan.bwrap_argv, _pairs(plan.bwrap_argv, "--bind")
    pairs = [(_store(host) / ".cache", host.home / ".cache"), (_store(host) / "hermes-cache-uv", host.root / "cache/uv"),
             (_store(host) / "hermes-cache-tool-stores", host.root / "cache/tool-stores")]
    for store, target in pairs:
        assert (str(store), str(target)) in binds and (str(target), str(target)) not in binds
        assert argv.index(str(host.home / "src")) < argv.index(str(store)) < argv.index("/dev/null")
        assert store.stat().st_mode & 0o777 == 0o700
    assert plan.private_paths == pairs and "starts empty" not in plan.warning
    assert not any("share/uv" in target for _, target in binds)
    assert dict(_pairs(argv, "--setenv"))["UV_TOOL_DIR"] == str(host.home / ".cache/uv-tools")


@pytest.mark.parametrize("tenant", [None, "", "..", "a/b"])
def test_no_usable_tenant_name_fails_the_build(tmp_path, tenant):
    host = _fake_host(tmp_path)
    with pytest.raises(kbs.SandboxUnavailable, match="folder name"):
        _build(host, tenant=tenant)
    assert not _store(host).parent.exists()


@pytest.mark.parametrize("link", [".hermes/cache/uv", ".hermes/cache/tool-stores",
                                  ".local/share/hermes-sandbox/app/.cache",
                                  ".local/share/hermes-sandbox/app/hermes-cache-uv",
                                  ".local/share/hermes-sandbox/app/hermes-cache-tool-stores"])
def test_a_planted_link_is_refused(tmp_path, link):
    host = _fake_host(tmp_path)
    path = host.home / link
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(host.home / "elsewhere")
    with pytest.raises(kbs.SandboxUnavailable, match="private cache"):
        _build(host)


@pytest.mark.parametrize("key", ["rw_paths", "private_paths"])
@pytest.mark.parametrize("listed", ["~/.cache", "~/.cache/uv", "~/.local/share/uv", "~/.local/share/uv/tools",
                                    "~/.local/share", "~/.hermes/cache/uv", "~/.hermes/cache/tool-stores",
                                    "~/.hermes/cache/tool-stores/abc"])
def test_a_folder_the_host_runs_code_from_cannot_be_listed(tmp_path, key, listed):
    host = _fake_host(tmp_path)
    for folder in (".cache/uv", ".local/share/uv/tools", ".hermes/cache/uv", ".hermes/cache/tool-stores/abc"):
        (host.home / folder).mkdir(parents=True)
    with pytest.raises(kbs.SandboxUnavailable, match=f"sandbox_{key}"):
        _build(host, **{key: [listed]})


@pytest.mark.parametrize("key", ["rw_paths", "private_paths"])
@pytest.mark.parametrize("listed", [".cache-x", ".local/share/uvx", ".local/share/kotlin"])
def test_a_folder_with_a_similar_name_can_be_listed(tmp_path, key, listed):
    host = _fake_host(tmp_path)
    (host.home / listed).mkdir(parents=True)
    plan = _build(host, **{key: [f"~/{listed}"]})
    plan.close()
    assert str(host.home / listed) in [target for _, target in _pairs(plan.bwrap_argv, "--bind")]


def test_a_folder_named_like_the_tool_stores_can_be_listed(tmp_path):
    """Only as a read-write folder: every private folder below the hermes root is refused."""
    host = _fake_host(tmp_path)
    folder = host.root / "cache/tool-stores-x"
    folder.mkdir()
    plan = _build(host, rw_paths=[str(folder)])
    plan.close()
    assert (str(folder), str(folder)) in _pairs(plan.bwrap_argv, "--bind")


@needs_bwrap
def test_preflight_defers_a_card_without_a_usable_tenant_name(tmp_path, monkeypatch):
    host = _fake_host(tmp_path)
    monkeypatch.setattr(Path, "home", lambda: host.home)
    monkeypatch.setenv("HERMES_HOME", str(host.root))
    monkeypatch.setattr(kbs, "_kanban_config", lambda: {"sandbox": "bwrap"})
    with pytest.raises(kbs.SandboxUnavailable, match="folder name"):
        kbs.thin_client_preflight(SimpleNamespace(id="t_1", tenant="a b", skills=[]))
    assert not _store(host).parent.exists()


# --- self-test ------------------------------------------------------------------------------

@needs_bwrap
@pytest.mark.parametrize("tenant", [None, "app"])
@pytest.mark.parametrize("bound_to", ["copy", "host"])
def test_selftest_fails_when_the_caches_are_the_hosts(host, monkeypatch, bound_to, tenant):
    uv, caches = host.home / ".local/share/uv", [host.home / ".cache", host.root / "cache/uv",
                                                  host.root / "cache/tool-stores"]
    for folder in caches[1:]:
        folder.mkdir()
    monkeypatch.setattr(Path, "home", lambda: host.home)
    for key, value in host.env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(kbs, "_kanban_config", dict)
    if bound_to == "host":
        monkeypatch.setattr(kbs, "_private_cache_binds", lambda *a, **kw: [
            arg for folder in (*caches, uv) for arg in ("--bind", str(folder), str(folder))])
    out = io.StringIO()
    kbs.run_selftest(hermes_root=host.root, as_json=True, stream=out, tenant=tenant)
    rows = {r["check"]: r["ok"] for r in json.loads(out.getvalue())["checks"]}
    assert rows[f"control path {uv} read-only"] is (bound_to == "copy")
    for folder in caches:
        assert rows[f"private folder {folder} writable"]
        assert rows[f"private folder {folder} is not the host's"] is (bound_to == "copy")
        assert not list(folder.glob(".sandbox-selftest-*"))
    assert _store(host, tenant or kbs.SELFTEST_TENANT).exists() is (bound_to == "copy")
