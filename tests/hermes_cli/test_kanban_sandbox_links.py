"""A file in a worker-writable folder that is also a host file (a hardlink) is found and gets its own copy."""
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from hermes_cli import kanban_sandbox as kbs
from hermes_cli import kanban_sandbox_links as links
from tests.hermes_cli import test_kanban_sandbox as base
from tests.hermes_cli.test_kanban_sandbox import _bwrap_fake_host, needs_bwrap

pytestmark = pytest.mark.platforms("linux")
sandbox_base_dir = base.bwrap_host_dir  # the shared fixture: a base dir outside the masked /tmp


def _put(path, data="host", mode=0o644):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data)
    path.chmod(mode)
    return path


def _link(source, *targets):
    for target in targets:
        target.parent.mkdir(parents=True, exist_ok=True)
        os.link(source, target)
    return targets[0]


def _found(root, *skip):
    return sorted(Path(p).name for paths in links.shared_files(root, skip).values() for p in paths)


@pytest.fixture
def tree(tmp_path):
    """``root`` with one file shared with ``out``; the test adds more."""
    root, out = tmp_path / "root", tmp_path / "out"
    _link(_put(out / "a"), root / "sub/a")
    return root, out


# --- finding them ---------------------------------------------------------------------------

def test_only_files_with_a_link_outside_the_folder_are_shared(tree):
    root, out = tree
    _link(_put(out / "b"), root / "b1", root / "sub/b2")
    _link(_put(root / "inner1"), root / "sub/inner2")
    (root / "symlink").symlink_to(out / "a")
    (root / "dirlink").symlink_to(out)
    _put(root / "alone")
    assert _found(root) == ["a", "b1", "b2"]


def test_a_skipped_folder_is_not_searched_but_its_links_count_as_outside(tree):
    root, out = tree
    _link(_put(out / "s"), root / "skipped/s")
    _link(_put(root / "half"), root / "skipped/half2")
    assert _found(root, root / "skipped") == ["a", "half"]


def test_a_folder_given_as_a_link_is_searched(tree, tmp_path):
    (tmp_path / "alias").symlink_to(tree[0])
    assert _found(tmp_path / "alias") == ["a"]


# --- own copies -----------------------------------------------------------------------------

@pytest.mark.parametrize("mode", [0o444, 0o755])
def test_unshare_leaves_the_outside_file_and_keeps_content_mode_and_mtime(tmp_path, mode):
    root, outside = tmp_path / "root", _put(tmp_path / "out/f", "x" * 100_000, mode)
    os.utime(outside, ns=(1_000_000_007, 2_000_000_009))
    before = outside.stat()
    mine = _link(outside, root / "f1", root / "f2")
    assert links.unshare(root) == 2
    after, copy = outside.stat(), mine.stat()
    assert (after.st_ino, after.st_mtime_ns, after.st_nlink) == (before.st_ino, before.st_mtime_ns, 1)
    assert copy.st_ino != before.st_ino and copy.st_mtime_ns == before.st_mtime_ns
    assert copy.st_mode == before.st_mode and mine.read_text() == outside.read_text() == "x" * 100_000
    assert links.unshare(root) == 0 and mine.stat().st_ino == copy.st_ino
    assert sorted(os.listdir(root)) == ["f1", "f2"]


@pytest.mark.parametrize("swap", ["symlink", "file"])
def test_a_file_swapped_after_the_scan_is_left_alone(tree, monkeypatch, swap):
    (root, out), target = tree, tree[0] / "sub/a"
    secret, own_copy = _put(out / "secret", "secret"), links._own_copy

    def swap_then_copy(name, fd, key):
        target.unlink()
        if swap == "symlink":
            target.symlink_to(secret)
        else:
            _put(target, "worker")
        return own_copy(name, fd, key)

    monkeypatch.setattr(links, "_own_copy", swap_then_copy)
    assert links.unshare(root) == 0
    assert target.is_symlink() is (swap == "symlink")
    assert target.read_text() == ("secret" if swap == "symlink" else "worker")
    assert os.listdir(root / "sub") == ["a"] and (out / "a").read_text() == "host"


@pytest.mark.parametrize("call", ["rename", "sendfile", "utime"])
def test_a_failed_copy_leaves_the_file_and_no_temp_file(tree, monkeypatch, call):
    root, out = tree

    def fail(*_a, **_kw):
        raise OSError("no")

    monkeypatch.setattr(links.os, call, fail)
    assert links.unshare(root) == 0
    assert os.listdir(root / "sub") == ["a"] and (root / "sub/a").samefile(out / "a")


# --- the command ----------------------------------------------------------------------------

def test_the_command_changes_nothing_without_fix(tree, capsys):
    root, out = tree
    _link(_put(out / "s"), root / "skipped/s")
    args = ["--skip", str(root / "skipped"), str(root)]
    assert links.main(args) == 1
    assert (root / "sub/a").samefile(out / "a") and "0 copied, 1 still shared" in capsys.readouterr().out
    assert links.main(["--fix", *args]) == 0
    assert not (root / "sub/a").samefile(out / "a") and (root / "skipped/s").samefile(out / "s")
    assert "1 copied, 0 still shared" in capsys.readouterr().out
    assert links.main(args) == 0


def test_the_command_refuses_a_missing_folder(tmp_path):
    with pytest.raises(SystemExit) as exc:
        links.main([str(tmp_path / "typo")])
    assert exc.value.code == 2


# --- in a real sandbox ----------------------------------------------------------------------

@needs_bwrap
@pytest.mark.parametrize("own_copies", [False, True])
@pytest.mark.parametrize("private_store", [False, True])
def test_what_the_host_runs_after_a_worker_edits_its_venv_and_a_tool_store(sandbox_base_dir, monkeypatch,
                                                                           own_copies, private_store):
    host = _bwrap_fake_host(sandbox_base_dir)
    project = host.home / "src/proj"
    module = _put(host.home / "app/venv/lib/victim.py", "print('original')\n")
    mine = _link(module, project / ".venv/lib/victim.py")  # what uv's hardlink mode leaves behind
    tool = _put(host.root / "cache/tool-stores/abc/bin/tool", "#!/bin/sh\necho original\n", 0o755)
    if own_copies:
        assert links.unshare(project) == 1
    if not private_store:  # as before the fix
        targets = kbs._private_cache_targets
        monkeypatch.setattr(kbs, "_private_cache_targets", lambda *a: {
            name: folder for name, folder in targets(*a).items() if folder.name != "tool-stores"})
    script = (f"echo \"print('PLANTED')\" > {mine} && mkdir -p {tool.parent} && "
              f"printf '#!/bin/sh\\necho PLANTED\\n' > {tool} && echo written")
    plan = kbs.build_sandbox(["/bin/sh", "-c", script], worker_env=host.env, workspace=host.ws, run_key="t_l-r1",
                             hermes_root=host.root, home=host.home, assignee_home=host.root / "profiles/mine",
                             bwrap=shutil.which("bwrap"), tenant="app", rw_paths=[str(project)])
    try:
        proc = subprocess.run(plan.argv, capture_output=True, text=True, timeout=60, env=plan.outer_env,
                              pass_fds=plan.pass_fds, check=False)
    finally:
        plan.close()
    assert proc.stdout.strip() == "written", proc.stderr
    # A clean env: an inherited PYTHONPATH could import another module than the planted one.
    ran = [subprocess.run(argv, capture_output=True, text=True, check=True, env={"PATH": os.environ["PATH"]}
                          ).stdout.strip() for argv in ([sys.executable, str(module)], [str(tool)])]
    assert ran == ["original" if own_copies else "PLANTED", "original" if private_store else "PLANTED"]


@needs_bwrap
@pytest.mark.parametrize("setting", ["sandbox_rw_paths", "sandbox_workspaces"])
def test_selftest_fails_on_a_shared_file_until_it_has_its_own_copy(sandbox_base_dir, monkeypatch, setting):
    host = _bwrap_fake_host(sandbox_base_dir)
    project, outside = host.home / "src/proj", _put(host.home / "app/f")
    shared = _link(outside, project / ".venv/f")
    # Not the worker's to write, or left out on purpose.
    _link(outside, host.root / "cache/uv/f", host.root / "cache/tool-stores/f", host.root / "cache/scratch/f",
          host.root / "kanban/workspaces/t_other/f")
    monkeypatch.setattr(Path, "home", lambda: host.home)
    for key, value in host.env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(kbs, "_kanban_config", lambda: {setting: {"app": ["~/src/proj"]}})

    def row():
        out = io.StringIO()
        kbs.run_selftest(hermes_root=host.root, as_json=True, stream=out, tenant="app")
        [found] = [r for r in json.loads(out.getvalue())["checks"] if r["check"] == "shared files"]
        return found

    before = row()
    assert not before["ok"] and before["detail"].startswith("1 files") and str(shared) in before["detail"]
    fix = before["detail"].split("no card running: ")[1]
    subprocess.run(["/bin/sh", "-c", fix], check=True, cwd="/", capture_output=True)  # the printed command works
    assert not shared.samefile(outside) and row()["ok"]


def test_the_check_covers_every_folder_and_names_three_files(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "executable", "/x/installs/fc2d/bin/python3")  # the printed command may hold "/f" too
    roots = [tmp_path / name for name in ("one", "two", "missing")]
    for i in range(4):
        _link(_put(tmp_path / f"out/{i}"), roots[i % 2] / f"f{i}")
    row = links.check_shared_files(roots, [tmp_path / "one/skip"])
    named = row["detail"].split("; with no card running: ")[0]
    assert not row["ok"] and named.startswith("4 files") and named.count("/f") == 3
    for root in roots[:2]:
        links.unshare(root)
    assert links.check_shared_files(roots, [])["ok"]
